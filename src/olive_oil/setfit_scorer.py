"""Contrastive SetFit auxiliary risk scorer for mid-volume adaptation (`50 <= N < 200`).

Trains strictly on the non-frozen Replay Buffer split, enforcing ``assert_no_frozen_leakage``
BEFORE creating run directories or running training. Supports an optional real ``setfit`` /
``sentence-transformers`` CPU backend plus a pure-Python deterministic contrastive-projection
+ Platt-calibrated logistic head backend (``local-cpu``) requiring zero heavy ML dependencies.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import os
import random
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from olive_oil.adapters.base import OutcomeKind
from olive_oil.config import OliveOilConfig
from olive_oil.fewshot import (
    Embedder,
    EmbeddingError,
    HashingEmbedder,
    OllamaEmbedder,
    cosine_similarity,
)
from olive_oil.leakage import (
    assert_no_frozen_leakage,
    build_frozen_index,
    compute_content_hash,
)
from olive_oil.normalize import redact_request, redact_text
from olive_oil.replay import (
    ReplayBufferEntry,
    load_replay_buffer,
    replay_buffer_path,
    select_training_split,
)
from olive_oil.schema import (
    AuxiliaryRiskSummary,
    CheckRequest,
    CheckResponse,
    Decision,
    HoldReason,
    Quote,
    Signal,
)
from olive_oil.signals import detect_signal_hits

__all__ = [
    "BORDERLINE_AUDIT_SIGNAL_KIND",
    "MissingSetFitDependencyError",
    "ResolvedSetFitBackend",
    "SetFitArtifact",
    "SetFitBackend",
    "SetFitHeadWeights",
    "SetFitRiskScore",
    "SetFitScorer",
    "SetFitTrainOptions",
    "SetFitTrainResult",
    "SetFitTrainingError",
    "build_setfit_text",
    "calibrate_response_with_setfit",
    "format_auxiliary_risk_note",
    "load_setfit_artifact",
    "load_setfit_scorer",
    "resolve_setfit_artifact_path",
    "run_train_setfit",
    "save_setfit_artifact",
]

logger = logging.getLogger(__name__)

SetFitBackend = Literal["auto", "setfit", "local-cpu"]
ResolvedSetFitBackend = Literal["setfit", "local-cpu"]
EmbedderKind = Literal["hashing", "ollama", "sentence_transformers", "setfit"]

BORDERLINE_AUDIT_SIGNAL_KIND = "setfit_borderline_audit"

_SUMMARY_MAX_CHARS = 900
_PATCH_EXCERPT_CHARS = 320
_REVIEW_EXCERPT_CHARS = 260
_DEFAULT_HASH_DIMS = 64


class MissingSetFitDependencyError(RuntimeError):
    """Raised when ``backend='setfit'`` is explicitly requested without ``setfit`` installed."""


class SetFitTrainingError(RuntimeError):
    """Raised when SetFit training input is invalid or empty."""


class SetFitRiskScore(BaseModel):
    """Advisory risk probability and borderline flag produced by a SetFit scorer."""

    model_config = ConfigDict(extra="forbid")

    hold_probability: float = Field(ge=0.0, le=1.0)
    raw_logit: float = 0.0
    borderline: bool = False
    scorer_run_id: str
    backend: ResolvedSetFitBackend


class SetFitHeadWeights(BaseModel):
    """Serialized pure-Python contrastive projection + Platt-calibrated logistic head."""

    model_config = ConfigDict(extra="forbid")

    input_dim: int = Field(ge=1)
    projection_dim: int = Field(ge=1)
    projection_matrix: list[list[float]]
    class_centroids: dict[str, list[float]] = Field(default_factory=dict)
    weights: list[float]
    bias: float
    platt_scale: float = 1.0
    platt_bias: float = 0.0


class SetFitArtifact(BaseModel):
    """Versioned SetFit auxiliary risk artifact saved under ``<data_dir>/runs/setfit-...``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    created_at: str
    backend: ResolvedSetFitBackend
    embedding_model: str
    embedder_kind: EmbedderKind
    embedding_dims: int = Field(default=_DEFAULT_HASH_DIMS, ge=1)
    setfit_model_dir: str | None = None
    head: SetFitHeadWeights | None = None
    borderline_low: float = Field(default=0.35, ge=0.0, le=1.0)
    borderline_high: float = Field(default=0.65, ge=0.0, le=1.0)
    train_source_ids: list[str] = Field(default_factory=list)
    train_sample_count: int = Field(default=0, ge=0)
    hold_sample_count: int = Field(default=0, ge=0)
    merge_sample_count: int = Field(default=0, ge=0)
    contrastive_pairs_count: int = Field(default=0, ge=0)
    train_brier_score: float = Field(default=0.0, ge=0.0, le=1.0)
    train_accuracy: float = Field(default=0.0, ge=0.0, le=1.0)
    contains_private_data: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class SetFitTrainResult(BaseModel):
    """Structured result returned by ``run_train_setfit``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    run_dir: str
    artifact_path: str
    summary_path: str
    artifact: SetFitArtifact

    @property
    def run_dir_path(self) -> Path:
        return Path(self.run_dir)


@dataclass(frozen=True, slots=True)
class SetFitTrainOptions:
    """Options controlling SetFit auxiliary risk scorer training."""

    replay_buffer_path: Path | None = None
    dataset_path: Path | None = None
    output_dir: Path | None = None
    run_id: str | None = None
    backend: SetFitBackend = "auto"
    sentence_transformer_model: str | None = None
    offline: bool = False
    num_iterations: int = 8
    projection_dim: int = 16
    public_frozen_dir: Path | None = None
    private_frozen_dir: Path | None = None
    seed: int = 42


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def _matvec(matrix: Sequence[Sequence[float]], vec: Sequence[float]) -> list[float]:
    nonzero = [(idx, val) for idx, val in enumerate(vec) if val != 0.0]
    if not nonzero:
        return [0.0 for _ in matrix]
    out: list[float] = []
    for row in matrix:
        total = 0.0
        for idx, val in nonzero:
            total += row[idx] * val
        out.append(total)
    return out


def build_setfit_text(
    request: CheckRequest,
    signals: Sequence[Signal] = (),
    config: OliveOilConfig | None = None,
) -> str:
    """Build a redacted, deterministic text representation for SetFit embedding and scoring."""
    safe_req = redact_request(request, config) if config is not None else redact_request(request)
    parts: list[str] = []
    if safe_req.repo:
        parts.append(f"repo: {safe_req.repo}")
    parts.append(f"request: {_clip(safe_req.request, 220)}")

    if safe_req.diff.sensitive_files:
        parts.append("sensitive_files: " + ", ".join(safe_req.diff.sensitive_files[:8]))
    if safe_req.diff.files:
        files_desc = ", ".join(f"{f.status}:{f.path}" for f in safe_req.diff.files[:10])
        parts.append(f"files: {files_desc}")

    if signals:
        sig_desc = "; ".join(
            f"{s.kind}:{redact_text(s.match, config, repo=safe_req.repo or None)}"
            for s in signals[:8]
        )
        parts.append(f"signals: {_clip(sig_desc, 200)}")

    if safe_req.review.findings:
        findings_text = " | ".join(
            f"[{f.severity}] {f.text}" for f in safe_req.review.findings[:4]
        )
        parts.append(f"review_findings: {_clip(findings_text, _REVIEW_EXCERPT_CHARS)}")
    if safe_req.review.notes:
        parts.append(f"review_notes: {_clip(safe_req.review.notes, _REVIEW_EXCERPT_CHARS)}")

    if safe_req.choices:
        choice_text = "; ".join(f"{c.topic}={c.chosen}" for c in safe_req.choices[:4])
        parts.append(f"choices: {_clip(choice_text, 160)}")

    if safe_req.diff.patch_summary:
        parts.append(f"patch: {_clip(safe_req.diff.patch_summary, _PATCH_EXCERPT_CHARS)}")

    joined = "\n".join(parts)
    if len(joined) > _SUMMARY_MAX_CHARS:
        return joined[: _SUMMARY_MAX_CHARS - 3].rstrip() + "..."
    return joined


def resolve_setfit_artifact_path(ref: str | Path) -> Path | None:
    """Return path to ``setfit-artifact.json`` if ``ref`` points to an artifact file or run dir."""
    candidate = Path(ref).expanduser()
    if candidate.is_file() and candidate.suffix.lower() == ".json":
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return None
        if isinstance(raw, dict) and "embedder_kind" in raw and "backend" in raw:
            return candidate
        return None
    if candidate.is_dir():
        nested = candidate / "setfit-artifact.json"
        if nested.is_file():
            return nested
    return None


def save_setfit_artifact(artifact: SetFitArtifact, path: Path) -> Path:
    """Atomically save a ``SetFitArtifact`` as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(artifact.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_setfit_artifact(path: str | Path) -> SetFitArtifact:
    """Load and validate a ``SetFitArtifact`` from a JSON file or run directory."""
    resolved = resolve_setfit_artifact_path(path)
    target = resolved if resolved is not None else Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"SetFit artifact not found: {target}")
    try:
        return SetFitArtifact.model_validate_json(target.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise ValueError(f"Invalid SetFit artifact at {target}: {exc}") from exc


def _load_dataset_records(path: Path) -> tuple[list[dict[str, Any]], list[ReplayBufferEntry]]:
    """Load raw JSONL/JSON records and coerce them into ``ReplayBufferEntry`` instances."""
    if not path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {path}")

    raw_records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            raw_records.append(parsed)
    else:
        parsed = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            for idx, item in enumerate(parsed, start=1):
                if not isinstance(item, dict):
                    raise ValueError(f"Expected JSON object at {path}[{idx}]")
                raw_records.append(item)
        elif isinstance(parsed, dict):
            raw_records.append(parsed)
        else:
            raise ValueError(f"Expected JSON object or array in {path}")

    now_iso = datetime.now(UTC).isoformat()
    entries: list[ReplayBufferEntry] = []
    for raw in raw_records:
        if "outcome" in raw and "label" in raw and "ingested_at" in raw:
            entries.append(ReplayBufferEntry.model_validate(raw))
            continue

        req = CheckRequest.model_validate(raw["request"])
        raw_decision = raw.get("expected_decision", raw.get("label", Decision.MERGE.value))
        label = Decision(raw_decision)
        raw_outcome = raw.get("outcome")
        if raw_outcome is not None:
            outcome = OutcomeKind(raw_outcome)
        else:
            outcome = OutcomeKind.HELD_FIXED if label == Decision.HOLD else OutcomeKind.MERGED_GOOD
        raw_reason = raw.get("expected_reason")
        reason = HoldReason(raw_reason) if raw_reason else None
        raw_quote = raw.get("expected_quote")
        quote = Quote.model_validate(raw_quote) if raw_quote else None
        entries.append(
            ReplayBufferEntry(
                schema_version=1,
                source_id=str(raw.get("source_id") or req.source_id),
                caller=str(raw.get("caller") or req.caller),
                repo=str(raw.get("repo") or req.repo),
                content_hash=str(raw.get("content_hash") or compute_content_hash(req)),
                outcome=outcome,
                label=label,
                weight=float(raw.get("weight", 1.0)),
                tags=list(raw.get("tags", [])),
                frozen_regression=bool(raw.get("frozen_regression", False)),
                hard_negative=bool(raw.get("hard_negative", False)),
                gate_held=bool(raw.get("gate_held", outcome == OutcomeKind.HELD_FIXED)),
                trainable=bool(raw.get("trainable", True)),
                included_in_balanced_split=bool(raw.get("included_in_balanced_split", True)),
                expected_reason=reason,
                expected_quote=quote,
                ingested_at=str(raw.get("ingested_at") or now_iso),
                request=req,
            )
        )
    return raw_records, entries


def _build_head_features(
    projected_unit: Sequence[float],
    centroids: dict[str, list[float]],
    *,
    signal_count: int,
    has_sensitive_files: bool,
) -> list[float]:
    sim_hold = cosine_similarity(projected_unit, centroids.get("hold", []))
    sim_merge = cosine_similarity(projected_unit, centroids.get("merge", []))
    sig_feat = min(max(0, signal_count), 5) / 5.0
    sens_feat = 1.0 if has_sensitive_files else 0.0
    return [*projected_unit, sim_hold, sim_merge, sig_feat, sens_feat]


def _fit_platt_calibration(
    logits: Sequence[float],
    labels: Sequence[int],
    weights: Sequence[float],
) -> tuple[float, float]:
    """Fit 2-parameter Platt sigmoid calibration with Bayesian target smoothing."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 1.0, 0.0

    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    targets = [t_pos if y == 1 else t_neg for y in labels]

    a = 1.0
    b = 0.0
    lr = 0.15
    reg = 1e-2
    total_w = sum(weights) or 1.0

    for _ in range(45):
        grad_a = 0.0
        grad_b = 0.0
        for z, t, w in zip(logits, targets, weights, strict=True):
            p = _sigmoid(a * z + b)
            err = (p - t) * w
            grad_a += err * z
            grad_b += err
        grad_a = grad_a / total_w + reg * (a - 1.0)
        grad_b = grad_b / total_w + reg * b
        a = max(0.25, min(4.0, a - lr * grad_a))
        b = max(-3.0, min(3.0, b - lr * grad_b))
    return round(a, 6), round(b, 6)


def _train_local_cpu_contrastive_head(
    embeddings: Sequence[Sequence[float]],
    labels: Sequence[int],
    weights: Sequence[float],
    signal_counts: Sequence[int],
    sensitive_flags: Sequence[bool],
    *,
    projection_dim: int,
    num_iterations: int,
    seed: int,
) -> tuple[SetFitHeadWeights, int, float, float]:
    """Train a pure-Python contrastive projection + calibrated logistic head on CPU."""
    n_samples = len(embeddings)
    if n_samples == 0:
        raise SetFitTrainingError("Cannot train SetFit scorer on zero trainable examples")

    in_dim = len(embeddings[0])
    proj_dim = max(4, min(projection_dim, in_dim))
    rng = random.Random(seed)
    scale = 1.0 / math.sqrt(in_dim)
    proj_matrix: list[list[float]] = [
        [rng.uniform(-scale, scale) for _ in range(in_dim)] for _ in range(proj_dim)
    ]

    pos_indices = [i for i, y in enumerate(labels) if y == 1]
    neg_indices = [i for i, y in enumerate(labels) if y == 0]

    # Generate balanced contrastive pairs (positive same-class + negative cross-class).
    pairs: list[tuple[int, int, float, float]] = []
    max_pairs_per_type = max(16, min(160, n_samples * 3))

    def _sample_same_class(indices: list[int], budget: int) -> None:
        if len(indices) < 2:
            return
        seen: set[tuple[int, int]] = set()
        attempts = 0
        while len(seen) < budget and attempts < budget * 4:
            attempts += 1
            i = rng.choice(indices)
            j = rng.choice(indices)
            if i == j:
                continue
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            pw = min(3.0, math.sqrt(weights[i] * weights[j]))
            pairs.append((key[0], key[1], 1.0, pw))

    _sample_same_class(pos_indices, max_pairs_per_type // 2)
    _sample_same_class(neg_indices, max_pairs_per_type // 2)

    if pos_indices and neg_indices:
        seen_neg: set[tuple[int, int]] = set()
        attempts = 0
        while len(seen_neg) < max_pairs_per_type and attempts < max_pairs_per_type * 4:
            attempts += 1
            i = rng.choice(pos_indices)
            j = rng.choice(neg_indices)
            key = (i, j)
            if key in seen_neg:
                continue
            seen_neg.add(key)
            pw = min(3.0, math.sqrt(weights[i] * weights[j]))
            pairs.append((i, j, 0.0, pw))

    # Stage 1: Contrastive CosineSimilarityLoss fine-tuning of projection matrix W.
    lr_proj = 0.08
    l2_proj = 1e-4
    iters = max(1, num_iterations)
    nonzero_embs: list[list[tuple[int, float]]] = [
        [(idx, val) for idx, val in enumerate(vec) if val != 0.0] for vec in embeddings
    ]

    for _epoch in range(iters):
        rng.shuffle(pairs)
        for i, j, target, pw in pairs:
            nz_i = nonzero_embs[i]
            nz_j = nonzero_embs[j]
            if not nz_i or not nz_j:
                continue
            u = [sum(row[d] * v for d, v in nz_i) for row in proj_matrix]
            v = [sum(row[d] * val for d, val in nz_j) for row in proj_matrix]
            norm_u = math.sqrt(sum(x * x for x in u))
            norm_v = math.sqrt(sum(x * x for x in v))
            if norm_u <= 1e-10 or norm_v <= 1e-10:
                continue
            u_hat = [x / norm_u for x in u]
            v_hat = [x / norm_v for x in v]
            sim = sum(a * b for a, b in zip(u_hat, v_hat, strict=True))
            grad_scale = pw * (sim - target)
            if abs(grad_scale) <= 1e-8:
                continue

            step = lr_proj * grad_scale
            for k in range(proj_dim):
                g_u = step * (v_hat[k] - sim * u_hat[k]) / norm_u
                g_v = step * (u_hat[k] - sim * v_hat[k]) / norm_v
                row = proj_matrix[k]
                if l2_proj > 0.0:
                    decay = 1.0 - lr_proj * l2_proj
                    for d, val in nz_i:
                        row[d] = row[d] * decay - g_u * val
                    for d, val in nz_j:
                        row[d] = row[d] * decay - g_v * val
                else:
                    for d, val in nz_i:
                        row[d] -= g_u * val
                    for d, val in nz_j:
                        row[d] -= g_v * val

    # Compute projected unit vectors and weighted class centroids.
    projected = [_l2_normalize(_matvec(proj_matrix, emb)) for emb in embeddings]

    def _centroid(indices: Sequence[int]) -> list[float]:
        if not indices:
            return [0.0] * proj_dim
        acc = [0.0] * proj_dim
        for idx in indices:
            w = weights[idx]
            p = projected[idx]
            for k in range(proj_dim):
                acc[k] += p[k] * w
        return _l2_normalize(acc)

    centroids = {
        "hold": [round(x, 6) for x in _centroid(pos_indices)],
        "merge": [round(x, 6) for x in _centroid(neg_indices)],
    }

    # Stage 2: Weighted L2-regularized logistic classification head.
    features = [
        _build_head_features(
            projected[i],
            centroids,
            signal_count=signal_counts[i],
            has_sensitive_files=sensitive_flags[i],
        )
        for i in range(n_samples)
    ]
    feat_dim = len(features[0])
    head_weights = [0.0] * feat_dim
    # Initialize bias from smoothed class prior so single-class edge cases behave sanely.
    prior_p = (len(pos_indices) + 1.0) / (n_samples + 2.0)
    bias = math.log(prior_p / (1.0 - prior_p))

    if pos_indices and neg_indices:
        lr_head = 0.35
        l2_head = 1e-2
        total_w = sum(weights) or 1.0
        for _ in range(80):
            grad_w = [0.0] * feat_dim
            grad_b = 0.0
            for fvec, y, w in zip(features, labels, weights, strict=True):
                z = bias + sum(hw * fv for hw, fv in zip(head_weights, fvec, strict=True))
                err = (_sigmoid(z) - float(y)) * w
                grad_b += err
                for k in range(feat_dim):
                    grad_w[k] += err * fvec[k]
            for k in range(feat_dim):
                head_weights[k] -= lr_head * (grad_w[k] / total_w + l2_head * head_weights[k])
            bias -= lr_head * (grad_b / total_w)

    raw_logits = [
        bias + sum(hw * fv for hw, fv in zip(head_weights, fvec, strict=True))
        for fvec in features
    ]
    platt_scale, platt_bias = _fit_platt_calibration(raw_logits, labels, weights)

    probs = [_sigmoid(platt_scale * z + platt_bias) for z in raw_logits]
    brier = sum((p - float(y)) ** 2 for p, y in zip(probs, labels, strict=True)) / n_samples
    correct = sum(1 for p, y in zip(probs, labels, strict=True) if (p >= 0.5) == (y == 1))
    accuracy = correct / n_samples

    rounded_proj = [[round(val, 6) for val in row] for row in proj_matrix]
    head = SetFitHeadWeights(
        input_dim=in_dim,
        projection_dim=proj_dim,
        projection_matrix=rounded_proj,
        class_centroids=centroids,
        weights=[round(w, 6) for w in head_weights],
        bias=round(bias, 6),
        platt_scale=platt_scale,
        platt_bias=platt_bias,
    )
    return head, len(pairs), round(brier, 6), round(accuracy, 6)


def _train_real_setfit_backend(
    *,
    setfit_mod: Any,
    datasets_mod: Any,
    texts: Sequence[str],
    labels: Sequence[int],
    st_model: str,
    model_dir: Path,
    num_iterations: int,
    seed: int,
) -> tuple[float, float]:
    """Train a real HuggingFace ``SetFitModel`` on CPU when optional ``setfit`` is installed."""
    dataset = datasets_mod.Dataset.from_dict({"text": list(texts), "label": list(labels)})
    model = setfit_mod.SetFitModel.from_pretrained(st_model)
    args = setfit_mod.TrainingArguments(
        batch_size=8,
        num_epochs=1,
        num_iterations=max(1, num_iterations),
        seed=seed,
        use_cpu=True,
    )
    trainer = setfit_mod.Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
    )
    trainer.train()
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_dir))

    raw_probs = model.predict_proba(list(texts))
    hold_probs: list[float] = []
    for row in raw_probs:
        p = float(row[1]) if len(row) >= 2 else float(row[0])
        hold_probs.append(max(0.0, min(1.0, p)))
    brier = sum((p - float(y)) ** 2 for p, y in zip(hold_probs, labels, strict=True)) / max(
        1, len(labels)
    )
    correct = sum(1 for p, y in zip(hold_probs, labels, strict=True) if (p >= 0.5) == (y == 1))
    accuracy = correct / max(1, len(labels))
    return round(brier, 6), round(accuracy, 6)


class SetFitScorer:
    """Loaded SetFit auxiliary risk scorer supporting both ``local-cpu`` and ``setfit`` models."""

    def __init__(
        self,
        artifact: SetFitArtifact,
        *,
        embedder: Embedder | None = None,
        http_client: httpx.Client | None = None,
        config: OliveOilConfig | None = None,
        loaded_setfit_model: Any | None = None,
    ) -> None:
        self.artifact = artifact
        self._embedder = embedder
        self._http_client = http_client
        self._config = config
        self._loaded_setfit_model = loaded_setfit_model

    def _resolve_embedder(self, config: OliveOilConfig) -> Embedder:
        if self._embedder is not None:
            return self._embedder
        if self.artifact.embedder_kind == "ollama":
            return OllamaEmbedder(
                base_url=config.inference.base_url,
                model=self.artifact.embedding_model,
                timeout_secs=config.inference.timeout_secs,
                http_client=self._http_client,
            )
        return HashingEmbedder(
            dims=self.artifact.embedding_dims,
            model=self.artifact.embedding_model,
        )

    def _score_local_cpu(
        self,
        text: str,
        *,
        signal_count: int,
        has_sensitive_files: bool,
        config: OliveOilConfig,
    ) -> tuple[float, float]:
        head = self.artifact.head
        if head is None:
            raise ValueError(f"SetFit artifact '{self.artifact.run_id}' missing local-cpu head")

        embedder = self._resolve_embedder(config)
        vectors = embedder.embed([text])
        if not vectors or len(vectors[0]) != head.input_dim:
            raise EmbeddingError(
                f"SetFit embedder '{embedder.model}' returned vector of incompatible dimension"
            )
        projected = _l2_normalize(_matvec(head.projection_matrix, vectors[0]))
        feats = _build_head_features(
            projected,
            head.class_centroids,
            signal_count=signal_count,
            has_sensitive_files=has_sensitive_files,
        )
        raw_logit = head.bias + sum(
            w * f for w, f in zip(head.weights, feats, strict=True)
        )
        prob = _sigmoid(head.platt_scale * raw_logit + head.platt_bias)
        return max(0.0, min(1.0, prob)), raw_logit

    def _score_real_setfit(self, text: str) -> tuple[float, float]:
        if self._loaded_setfit_model is None:
            if not self.artifact.setfit_model_dir:
                raise ValueError(
                    f"SetFit artifact '{self.artifact.run_id}' missing setfit_model_dir"
                )
            try:
                setfit_mod = importlib.import_module("setfit")
            except ModuleNotFoundError as exc:
                raise MissingSetFitDependencyError(
                    "Optional dependency 'setfit' is required to load a HuggingFace SetFit model."
                ) from exc
            self._loaded_setfit_model = setfit_mod.SetFitModel.from_pretrained(
                self.artifact.setfit_model_dir
            )

        raw_probs = self._loaded_setfit_model.predict_proba([text])
        row = raw_probs[0]
        prob = float(row[1]) if len(row) >= 2 else float(row[0])
        prob = max(1e-6, min(1.0 - 1e-6, prob))
        raw_logit = math.log(prob / (1.0 - prob))
        return prob, raw_logit

    def score(
        self,
        request: CheckRequest,
        signals: Sequence[Signal] = (),
        config: OliveOilConfig | None = None,
    ) -> SetFitRiskScore:
        """Score a single merge-check request for advisory hold risk probability."""
        base_cfg = config if config is not None else self._config
        effective = base_cfg.for_repo(request.repo) if base_cfg is not None else OliveOilConfig()
        text = build_setfit_text(request, signals, effective)
        if self.artifact.backend == "setfit":
            prob, raw_logit = self._score_real_setfit(text)
        else:
            prob, raw_logit = self._score_local_cpu(
                text,
                signal_count=len(signals),
                has_sensitive_files=bool(request.diff.sensitive_files),
                config=effective,
            )

        low = effective.setfit.borderline_low
        high = effective.setfit.borderline_high
        prob_rounded = round(prob, 4)
        return SetFitRiskScore(
            hold_probability=prob_rounded,
            raw_logit=round(raw_logit, 6),
            borderline=low <= prob_rounded <= high,
            scorer_run_id=self.artifact.run_id,
            backend=self.artifact.backend,
        )


def load_setfit_scorer(
    path: str | Path,
    *,
    embedder: Embedder | None = None,
    http_client: httpx.Client | None = None,
    config: OliveOilConfig | None = None,
) -> SetFitScorer:
    """Load a persisted SetFit artifact into a callable ``SetFitScorer``."""
    artifact = load_setfit_artifact(path)
    return SetFitScorer(
        artifact,
        embedder=embedder,
        http_client=http_client,
        config=config,
    )


def format_auxiliary_risk_note(score: SetFitRiskScore) -> str:
    """Format a concise advisory note for Stage B prompt context (outside allowed_sections)."""
    band = "borderline" if score.borderline else "non-borderline"
    return (
        f"setfit scorer={score.scorer_run_id} hold_probability={score.hold_probability:.3f} "
        f"({band}; advisory only, never hold without verbatim quote)"
    )


def calibrate_response_with_setfit(
    response: CheckResponse,
    risk_score: SetFitRiskScore,
    config: OliveOilConfig,
) -> CheckResponse:
    """Calibrate confidence metadata and set advisory audit flags without changing the verdict.

    Strictly preserves Stage C invariants: ``decision``, ``reason``, ``quote``, and
    ``fallback_applied`` are NEVER mutated, and merges are NEVER silently hard-blocked.
    """
    sf_cfg = config.setfit
    p_hold = risk_score.hold_probability
    raw_conf = response.confidence
    is_borderline = sf_cfg.borderline_low <= p_hold <= sf_cfg.borderline_high

    audit_recommended = False
    audit_reason: str | None = None

    if response.fallback_applied is not None:
        calibrated_conf = raw_conf
        if p_hold >= sf_cfg.borderline_low:
            audit_recommended = True
            audit_reason = "fallback_with_elevated_risk"
    else:
        p_agree = p_hold if response.decision == Decision.HOLD else (1.0 - p_hold)
        weight = sf_cfg.calibration_weight
        calibrated_conf = round(
            max(0.0, min(1.0, (1.0 - weight) * raw_conf + weight * p_agree)),
            4,
        )
        disagrees = (
            response.decision == Decision.MERGE and p_hold > sf_cfg.borderline_high
        ) or (
            response.decision == Decision.HOLD and p_hold < sf_cfg.borderline_low
        )
        if is_borderline:
            audit_recommended = True
            audit_reason = "borderline_risk_score"
        elif disagrees:
            audit_recommended = True
            audit_reason = "scorer_judge_disagreement"

    aux_summary = AuxiliaryRiskSummary(
        scorer=risk_score.scorer_run_id,
        hold_probability=p_hold,
        raw_judge_confidence=raw_conf,
        calibrated_confidence=calibrated_conf,
        borderline=is_borderline,
        audit_recommended=audit_recommended,
        audit_reason=audit_reason,
    )

    updated_signals = list(response.signals)
    if audit_recommended:
        updated_signals.append(
            Signal(
                kind=BORDERLINE_AUDIT_SIGNAL_KIND,
                source="auxiliary_risk",
                match=f"hold_probability={p_hold:.3f} ({audit_reason or 'audit'})",
            )
        )

    return response.model_copy(
        update={
            "confidence": calibrated_conf,
            "signals": updated_signals,
            "audit_flag": audit_recommended,
            "auxiliary_risk": aux_summary,
        }
    )


def run_train_setfit(
    config: OliveOilConfig,
    options: SetFitTrainOptions,
    *,
    entries: Sequence[ReplayBufferEntry] | None = None,
    embedder: Embedder | None = None,
    http_client: httpx.Client | None = None,
) -> SetFitTrainResult:
    """Train a contrastive SetFit auxiliary risk scorer on CPU over the non-frozen split."""
    frozen_index = build_frozen_index(
        public_dir=options.public_frozen_dir,
        private_dir=options.private_frozen_dir,
        config=config,
    )

    # 1. Load source records and enforce HARD frozen-suite leakage guard BEFORE touching disk.
    raw_entries: list[ReplayBufferEntry]
    contains_private = True
    if entries is not None:
        raw_entries = list(entries)
        assert_no_frozen_leakage(
            [
                e.model_dump(mode="python")
                for e in raw_entries
                if e.trainable and not e.frozen_regression
            ],
            frozen_index=frozen_index,
        )
    elif options.dataset_path is not None:
        raw_dicts, raw_entries = _load_dataset_records(options.dataset_path)
        assert_no_frozen_leakage(raw_dicts, frozen_index=frozen_index)
        assert_no_frozen_leakage(
            [e.model_dump(mode="python") for e in raw_entries],
            frozen_index=frozen_index,
        )
    else:
        buf_path = (
            options.replay_buffer_path
            if options.replay_buffer_path is not None
            else replay_buffer_path(config)
        )
        raw_entries = load_replay_buffer(buf_path)
        assert_no_frozen_leakage(
            [
                e.model_dump(mode="python")
                for e in raw_entries
                if e.trainable and not e.frozen_regression
            ],
            frozen_index=frozen_index,
        )

    # 2. Select balanced non-frozen training split + defense-in-depth leakage assertion.
    selected_entries = select_training_split(
        raw_entries,
        config=config,
        public_frozen_dir=options.public_frozen_dir,
        private_frozen_dir=options.private_frozen_dir,
        balance_good_merges=True,
        seed=options.seed,
    )
    assert_no_frozen_leakage(
        [e.model_dump(mode="python") for e in selected_entries],
        frozen_index=frozen_index,
    )
    if not selected_entries:
        raise SetFitTrainingError(
            "No trainable non-frozen examples available in Replay Buffer for SetFit training"
        )

    # 3. Redact requests before embedding, training, or persistence.
    redacted_entries = [
        e.model_copy(update={"request": redact_request(e.request, config)})
        for e in selected_entries
    ]
    texts: list[str] = []
    labels: list[int] = []
    weights: list[float] = []
    signal_counts: list[int] = []
    sensitive_flags: list[bool] = []

    for entry in redacted_entries:
        effective = config.for_repo(entry.repo)
        hits = detect_signal_hits(entry.request, effective)
        signals = [h.to_signal() for h in hits]
        texts.append(build_setfit_text(entry.request, signals, effective))
        labels.append(1 if entry.label == Decision.HOLD else 0)
        weights.append(float(entry.weight))
        signal_counts.append(len(signals))
        sensitive_flags.append(bool(entry.request.diff.sensitive_files))

    hold_count = sum(labels)
    merge_count = len(labels) - hold_count

    # 4. Resolve backend (optional real `setfit` vs pure-Python `local-cpu`).
    setfit_mod: Any = None
    datasets_mod: Any = None
    resolved_backend: ResolvedSetFitBackend = "local-cpu"

    if options.backend in {"setfit", "auto"}:
        try:
            setfit_mod = importlib.import_module("setfit")
            importlib.import_module("sentence_transformers")
            datasets_mod = importlib.import_module("datasets")
        except ModuleNotFoundError as exc:
            if options.backend == "setfit":
                raise MissingSetFitDependencyError(
                    "Optional dependencies 'setfit', 'sentence-transformers', and 'datasets' "
                    "are not installed. Install them or use --backend local-cpu / --backend auto."
                ) from exc
            setfit_mod = None
            datasets_mod = None
        if setfit_mod is not None and datasets_mod is not None and (
            options.backend == "setfit" or not options.offline
        ):
            resolved_backend = "setfit"

    now = datetime.now(UTC)
    run_id = options.run_id or f"setfit-{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
    run_dir = (
        Path(options.output_dir).expanduser().resolve()
        if options.output_dir is not None
        else (Path(config.storage.data_dir).expanduser() / "runs" / run_id).resolve()
    )

    head: SetFitHeadWeights | None = None
    setfit_model_dir_str: str | None = None
    contrastive_pairs_count = 0
    embedding_fallback_used = False
    embedder_kind: EmbedderKind
    embedding_model: str
    embedding_dims = _DEFAULT_HASH_DIMS

    if resolved_backend == "setfit":
        st_model = (
            options.sentence_transformer_model
            or config.setfit.sentence_transformer_model
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        model_dir = run_dir / "setfit-model"
        train_brier, train_acc = _train_real_setfit_backend(
            setfit_mod=setfit_mod,
            datasets_mod=datasets_mod,
            texts=texts,
            labels=labels,
            st_model=st_model,
            model_dir=model_dir,
            num_iterations=options.num_iterations,
            seed=options.seed,
        )
        setfit_model_dir_str = str(model_dir)
        embedder_kind = "setfit"
        embedding_model = st_model
        contrastive_pairs_count = len(texts) * max(1, options.num_iterations)
    else:
        active_embedder: Embedder
        if embedder is not None:
            active_embedder = embedder
            embedder_kind = (
                "ollama" if isinstance(embedder, OllamaEmbedder) else "hashing"
            )
        elif options.offline:
            active_embedder = HashingEmbedder(dims=_DEFAULT_HASH_DIMS, model="local-hash-v1")
            embedder_kind = "hashing"
        else:
            active_embedder = OllamaEmbedder(
                base_url=config.inference.base_url,
                model=config.setfit.embedding_model,
                timeout_secs=config.inference.timeout_secs,
                http_client=http_client,
            )
            embedder_kind = "ollama"

        try:
            vectors = active_embedder.embed(texts)
        except EmbeddingError:
            logger.warning(
                "Embedding model '%s' unavailable during SetFit training; falling back to "
                "deterministic local hashing embeddings.",
                active_embedder.model,
                exc_info=True,
            )
            embedding_fallback_used = True
            active_embedder = HashingEmbedder(dims=_DEFAULT_HASH_DIMS, model="local-hash-v1")
            embedder_kind = "hashing"
            vectors = active_embedder.embed(texts)

        embedding_model = active_embedder.model
        embedding_dims = len(vectors[0]) if vectors else _DEFAULT_HASH_DIMS
        head, contrastive_pairs_count, train_brier, train_acc = _train_local_cpu_contrastive_head(
            vectors,
            labels,
            weights,
            signal_counts,
            sensitive_flags,
            projection_dim=options.projection_dim,
            num_iterations=options.num_iterations,
            seed=options.seed,
        )
        run_dir.mkdir(parents=True, exist_ok=True)

    artifact = SetFitArtifact(
        schema_version=1,
        run_id=run_id,
        created_at=now.isoformat(),
        backend=resolved_backend,
        embedding_model=embedding_model,
        embedder_kind=embedder_kind,
        embedding_dims=embedding_dims,
        setfit_model_dir=setfit_model_dir_str,
        head=head,
        borderline_low=config.setfit.borderline_low,
        borderline_high=config.setfit.borderline_high,
        train_source_ids=[e.source_id for e in redacted_entries],
        train_sample_count=len(redacted_entries),
        hold_sample_count=hold_count,
        merge_sample_count=merge_count,
        contrastive_pairs_count=contrastive_pairs_count,
        train_brier_score=train_brier,
        train_accuracy=train_acc,
        contains_private_data=contains_private,
        metadata={
            "frozen_cases_checked": frozen_index.case_count,
            "leakage_guard_passed": True,
            "offline": options.offline,
            "embedding_fallback_used": embedding_fallback_used,
            "num_iterations": options.num_iterations,
            "seed": options.seed,
        },
    )

    artifact_path = run_dir / "setfit-artifact.json"
    save_setfit_artifact(artifact, artifact_path)

    summary_path = run_dir / "train-summary.json"
    result = SetFitTrainResult(
        schema_version=1,
        run_id=run_id,
        run_dir=str(run_dir),
        artifact_path=str(artifact_path),
        summary_path=str(summary_path),
        artifact=artifact,
    )
    tmp_summary = summary_path.with_name(f".{summary_path.name}.tmp")
    tmp_summary.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_summary, summary_path)

    return result
