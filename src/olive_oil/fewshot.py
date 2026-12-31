"""Few-shot mistake bank construction and Ollama embedding retrieval (`qwen3-embedding:0.6b`)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from olive_oil.adapters.base import OutcomeKind
from olive_oil.config import OliveOilConfig
from olive_oil.leakage import assert_no_frozen_leakage, build_frozen_index, compute_content_hash
from olive_oil.normalize import redact_request, redact_text
from olive_oil.replay import ReplayBufferEntry, select_training_split
from olive_oil.schema import CheckRequest, Decision, HoldReason, Quote, Signal

__all__ = [
    "Embedder",
    "EmbeddingError",
    "FewShotExemplar",
    "FewShotMistakeBank",
    "HashingEmbedder",
    "OllamaEmbedder",
    "RetrievedExemplar",
    "build_exemplar_from_entry",
    "build_mistake_bank",
    "build_query_summary",
    "cosine_similarity",
    "fewshot_bank_path",
    "format_exemplar_for_prompt",
    "load_mistake_bank",
    "retrieve_exemplars",
    "save_mistake_bank",
]

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_./:-]{2,}", re.IGNORECASE)
_SUMMARY_MAX_CHARS = 700
_PATCH_EXCERPT_CHARS = 240
_REVIEW_EXCERPT_CHARS = 220


class EmbeddingError(RuntimeError):
    """Raised when generating text embeddings fails."""


@runtime_checkable
class Embedder(Protocol):
    """Pluggable text-embedding interface for mistake-bank indexing and retrieval."""

    model: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one float embedding vector per input string."""


class OllamaEmbedder:
    """Synchronous HTTP client for Ollama embeddings (defaults to `qwen3-embedding:0.6b`)."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen3-embedding:0.6b",
        timeout_secs: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_secs = timeout_secs
        self._http_client = http_client

    def _post_json(self, url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            if self._http_client is not None:
                resp = self._http_client.post(url, json=payload, timeout=self.timeout_secs)
            else:
                with httpx.Client(timeout=self.timeout_secs) as client:
                    resp = client.post(url, json=payload)
            if resp.status_code == 404:
                return 404, {}
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
            raise EmbeddingError(f"Embedding request to {url} failed: {exc}") from exc
        if not isinstance(data, dict):
            raise EmbeddingError(f"Embedding endpoint {url} returned non-object JSON")
        return resp.status_code, data

    def _parse_vector(self, raw: Any) -> list[float]:
        if not isinstance(raw, list) or not raw:
            raise EmbeddingError("Embedding vector is empty or malformed")
        try:
            return [float(v) for v in raw]
        except (TypeError, ValueError) as exc:
            raise EmbeddingError(f"Embedding vector contains non-numeric entry: {exc}") from exc

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts using Ollama `/api/embed` (falling back to `/api/embeddings`)."""
        items = list(texts)
        if not items:
            return []

        url = f"{self.base_url}/api/embed"
        status, data = self._post_json(url, {"model": self.model, "input": items})
        if status == 404:
            # Older Ollama versions expose single-input `/api/embeddings`.
            legacy_url = f"{self.base_url}/api/embeddings"
            vectors: list[list[float]] = []
            for text in items:
                legacy_status, legacy_data = self._post_json(
                    legacy_url, {"model": self.model, "prompt": text}
                )
                if legacy_status == 404:
                    raise EmbeddingError(f"Ollama embedding endpoints not found at {self.base_url}")
                vectors.append(self._parse_vector(legacy_data.get("embedding")))
            return vectors

        raw_embeddings = data.get("embeddings")
        if isinstance(raw_embeddings, list):
            if len(raw_embeddings) != len(items):
                raise EmbeddingError(
                    f"Ollama returned {len(raw_embeddings)} embeddings for {len(items)} inputs"
                )
            return [self._parse_vector(vec) for vec in raw_embeddings]

        single = data.get("embedding")
        if single is not None and len(items) == 1:
            return [self._parse_vector(single)]

        raise EmbeddingError("Ollama `/api/embed` response missing `embeddings` list")


class HashingEmbedder:
    """Deterministic lightweight local bag-of-tokens embedder for offline CPU optimization/tests."""

    def __init__(self, *, dims: int = 64, model: str = "local-hash-v1") -> None:
        self.dims = max(8, dims)
        self.model = model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            tokens = _TOKEN_RE.findall(text.lower())
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:4], "big") % self.dims
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vec[bucket] += sign
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 0.0:
                vec = [round(x / norm, 6) for x in vec]
            vectors.append(vec)
        return vectors


class FewShotExemplar(BaseModel):
    """Single redacted historical exemplar stored in the few-shot mistake bank."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    source_id: str
    content_hash: str
    repo: str = ""
    outcome: OutcomeKind
    decision: Decision
    reason: HoldReason | None = None
    quote: Quote | None = None
    weight: float = Field(default=1.0, gt=0.0)
    tags: list[str] = Field(default_factory=list)
    summary_text: str
    lesson: str = ""
    embedding: list[float] = Field(default_factory=list)


class FewShotMistakeBank(BaseModel):
    """Persisted collection of embedded, redacted non-frozen historical exemplars."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    embedding_model: str = "qwen3-embedding:0.6b"
    created_at: str
    exemplars: list[FewShotExemplar] = Field(default_factory=list)


class RetrievedExemplar(BaseModel):
    """Exemplar returned from similarity search with its cosine similarity score."""

    model_config = ConfigDict(extra="forbid")

    exemplar: FewShotExemplar
    similarity: float


def fewshot_bank_path(config: OliveOilConfig) -> Path:
    """Resolve the active few-shot mistake bank path from config."""
    configured = config.fewshot.bank_path.strip()
    if configured:
        return Path(configured).expanduser()
    return Path(config.storage.data_dir).expanduser() / "private" / "fewshot_bank.json"


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    if denom <= 0.0:
        return 0.0
    return dot / denom


def _clip(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def build_query_summary(
    request: CheckRequest,
    signals: Sequence[Signal] = (),
    config: OliveOilConfig | None = None,
) -> str:
    """Build a concise, redacted text representation of a request for embedding/retrieval."""
    safe_req = redact_request(request, config) if config is not None else redact_request(request)
    parts: list[str] = []
    if safe_req.repo:
        parts.append(f"repo: {safe_req.repo}")
    parts.append(f"request: {_clip(safe_req.request, 200)}")

    if safe_req.diff.sensitive_files:
        parts.append("sensitive_files: " + ", ".join(safe_req.diff.sensitive_files[:6]))
    if safe_req.diff.files:
        file_list = ", ".join(f.path for f in safe_req.diff.files[:8])
        parts.append(f"files: {file_list}")
    if signals:
        sig_text = "; ".join(f"{s.kind}:{redact_text(s.match, config, repo=safe_req.repo or None)}"
                             for s in signals[:5])
        parts.append(f"signals: {_clip(sig_text, 160)}")
    if safe_req.review.findings:
        finding_text = " | ".join(f.text for f in safe_req.review.findings[:3])
        parts.append(f"review: {_clip(finding_text, _REVIEW_EXCERPT_CHARS)}")
    elif safe_req.review.notes:
        parts.append(f"review: {_clip(safe_req.review.notes, _REVIEW_EXCERPT_CHARS)}")
    if safe_req.diff.patch_summary:
        parts.append(f"patch: {_clip(safe_req.diff.patch_summary, _PATCH_EXCERPT_CHARS)}")

    summary = "\n".join(parts)
    if len(summary) > _SUMMARY_MAX_CHARS:
        summary = summary[: _SUMMARY_MAX_CHARS - 3].rstrip() + "..."
    return summary


def _default_lesson(entry: ReplayBufferEntry) -> str:
    if entry.outcome == OutcomeKind.HELD_OVERRIDDEN:
        return (
            "Owner overrode a previous hold on a similar PR; return merge unless concrete "
            "evidence matches one of the 5 canonical hold reasons."
        )
    if entry.label == Decision.HOLD:
        reason_label = entry.expected_reason.value if entry.expected_reason else "canonical_hold"
        return f"Confirmed historical hold ({reason_label}); ground hold with a verbatim quote."
    return "Confirmed clean merge after Step 1 checks passed."


def build_exemplar_from_entry(
    entry: ReplayBufferEntry,
    config: OliveOilConfig,
    *,
    embedding: Sequence[float] = (),
) -> FewShotExemplar:
    """Convert a ReplayBufferEntry into a redacted ``FewShotExemplar``."""
    safe_req = redact_request(entry.request, config)
    summary = build_query_summary(safe_req, config=config)
    safe_quote = (
        Quote(
            source=entry.expected_quote.source,
            text=redact_text(entry.expected_quote.text, config, repo=entry.repo or None),
        )
        if entry.expected_quote is not None
        else None
    )
    lesson = redact_text(_default_lesson(entry), config, repo=entry.repo or None)
    return FewShotExemplar(
        schema_version=1,
        source_id=entry.source_id,
        content_hash=compute_content_hash(safe_req),
        repo=entry.repo,
        outcome=entry.outcome,
        decision=entry.label,
        reason=entry.expected_reason if entry.label == Decision.HOLD else None,
        quote=safe_quote if entry.label == Decision.HOLD else None,
        weight=entry.weight,
        tags=list(entry.tags),
        summary_text=summary,
        lesson=lesson,
        embedding=[float(x) for x in embedding],
    )


def _exemplar_priority_key(entry: ReplayBufferEntry) -> tuple[int, float, str]:
    """Rank mistake/correction rows first so cold-start banks focus on high-signal lessons."""
    outcome_rank = {
        OutcomeKind.HELD_OVERRIDDEN: 0,
        OutcomeKind.HELD_FIXED: 1,
        OutcomeKind.MERGED_GOOD: 2,
        OutcomeKind.MERGED_REVERTED: 3,
        OutcomeKind.UNLABELED: 4,
    }[entry.outcome]
    return (outcome_rank, -entry.weight, entry.source_id)


def build_mistake_bank(
    entries: Sequence[ReplayBufferEntry],
    config: OliveOilConfig,
    *,
    embedder: Embedder | None = None,
    http_client: httpx.Client | None = None,
    public_frozen_dir: Path | None = None,
    private_frozen_dir: Path | None = None,
    max_exemplars: int = 100,
    include_good_merges: bool = True,
    seed: int = 42,
) -> FewShotMistakeBank:
    """Build an embedded, redacted, leakage-guarded mistake bank from non-frozen Replay entries."""
    frozen_index = build_frozen_index(
        public_dir=public_frozen_dir,
        private_dir=private_frozen_dir,
        config=config,
    )
    trainable = select_training_split(
        entries,
        config=config,
        public_frozen_dir=public_frozen_dir,
        private_frozen_dir=private_frozen_dir,
        balance_good_merges=True,
        seed=seed,
    )
    assert_no_frozen_leakage(
        [e.model_dump(mode="python") for e in trainable],
        frozen_index=frozen_index,
    )

    if not include_good_merges:
        trainable = [e for e in trainable if e.outcome != OutcomeKind.MERGED_GOOD]

    ranked = sorted(trainable, key=_exemplar_priority_key)[: max(0, max_exemplars)]

    active_embedder: Embedder = (
        embedder
        if embedder is not None
        else OllamaEmbedder(
            base_url=config.inference.base_url,
            model=config.fewshot.embedding_model,
            timeout_secs=config.inference.timeout_secs,
            http_client=http_client,
        )
    )

    exemplars = [build_exemplar_from_entry(e, config) for e in ranked]
    if exemplars:
        summaries = [ex.summary_text for ex in exemplars]
        vectors = active_embedder.embed(summaries)
        exemplars = [
            ex.model_copy(update={"embedding": vec})
            for ex, vec in zip(exemplars, vectors, strict=True)
        ]

    return FewShotMistakeBank(
        schema_version=1,
        embedding_model=active_embedder.model,
        created_at=datetime.now(UTC).isoformat(),
        exemplars=exemplars,
    )


def save_mistake_bank(bank: FewShotMistakeBank, path: Path) -> Path:
    """Atomically save a ``FewShotMistakeBank`` as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(bank.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_mistake_bank(path: Path) -> FewShotMistakeBank | None:
    """Load a ``FewShotMistakeBank`` from JSON (returns None if file does not exist)."""
    if not path.is_file():
        return None
    try:
        return FewShotMistakeBank.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise ValueError(f"Malformed few-shot mistake bank at {path}: {exc}") from exc


def format_exemplar_for_prompt(item: FewShotExemplar | RetrievedExemplar) -> str:
    """Render one historical exemplar concisely for Stage B prompt injection."""
    ex = item.exemplar if isinstance(item, RetrievedExemplar) else item
    header = f"Example ({ex.outcome.value} -> decision={ex.decision.value}"
    if ex.reason is not None:
        header += f", reason={ex.reason.value}"
    header += "):"
    lines = [header, f"  Summary: {_clip(ex.summary_text, 240)}"]
    if ex.quote is not None:
        lines.append(f"  Quote ({ex.quote.source.value}): {_clip(ex.quote.text, 120)}")
    if ex.lesson:
        lines.append(f"  Lesson: {_clip(ex.lesson, 160)}")
    return "\n".join(lines)


def retrieve_exemplars(
    request: CheckRequest,
    signals: Sequence[Signal],
    config: OliveOilConfig,
    *,
    bank: FewShotMistakeBank | None = None,
    extra_exemplars: Sequence[FewShotExemplar] = (),
    embedder: Embedder | None = None,
    http_client: httpx.Client | None = None,
    top_k: int | None = None,
) -> list[RetrievedExemplar]:
    """Retrieve the most similar historical mistake exemplars for a request.

    Fast-paths to ``[]`` with zero network calls when disabled, ``top_k <= 0``, or the
    bank is absent/empty. Gracefully returns ``[]`` if embedding inference fails.
    """
    effective = config.for_repo(request.repo)
    fs_cfg = effective.fewshot
    k = fs_cfg.top_k if top_k is None else top_k
    if not fs_cfg.enabled or k <= 0:
        return []

    candidate_exemplars: list[FewShotExemplar] = []
    seen_ids: set[str] = set()

    for ex in extra_exemplars:
        if ex.source_id not in seen_ids:
            seen_ids.add(ex.source_id)
            candidate_exemplars.append(ex)

    loaded_bank = bank
    if loaded_bank is None:
        bpath = fewshot_bank_path(effective)
        if bpath.is_file():
            try:
                loaded_bank = load_mistake_bank(bpath)
            except ValueError:
                logger.warning("Failed to load few-shot bank from %s", bpath, exc_info=True)
                loaded_bank = None

    if loaded_bank is not None:
        for ex in loaded_bank.exemplars:
            if ex.source_id not in seen_ids:
                seen_ids.add(ex.source_id)
                candidate_exemplars.append(ex)

    if not candidate_exemplars:
        return []

    # Exclude self-matches by source_id or redacted content hash.
    query_hash = compute_content_hash(redact_request(request, effective))
    eligible = [
        ex
        for ex in candidate_exemplars
        if ex.source_id != request.source_id and ex.content_hash != query_hash
    ]
    if not eligible:
        return []

    embedded_eligible = [ex for ex in eligible if ex.embedding]
    if not embedded_eligible:
        # Static exemplars without embeddings (e.g., from an offline DSPy bundle)
        ranked_static = sorted(eligible, key=lambda e: (-e.weight, e.source_id))[:k]
        return [RetrievedExemplar(exemplar=ex, similarity=1.0) for ex in ranked_static]

    embed_model = (
        loaded_bank.embedding_model
        if loaded_bank is not None and loaded_bank.embedding_model
        else fs_cfg.embedding_model
    )
    active_embedder: Embedder = (
        embedder
        if embedder is not None
        else OllamaEmbedder(
            base_url=effective.inference.base_url,
            model=embed_model,
            timeout_secs=effective.inference.timeout_secs,
            http_client=http_client,
        )
    )

    query_text = build_query_summary(request, signals, effective)
    try:
        query_vecs = active_embedder.embed([query_text])
    except EmbeddingError:
        logger.warning(
            "Embedding lookup failed for model %s; proceeding without few-shot exemplars",
            active_embedder.model,
            exc_info=True,
        )
        return []

    if not query_vecs or not query_vecs[0]:
        return []
    query_vec = query_vecs[0]

    scored: list[RetrievedExemplar] = []
    for ex in embedded_eligible:
        if len(ex.embedding) != len(query_vec):
            continue
        sim = cosine_similarity(query_vec, ex.embedding)
        if sim >= fs_cfg.min_similarity:
            scored.append(RetrievedExemplar(exemplar=ex, similarity=round(sim, 6)))

    scored.sort(key=lambda item: (-item.similarity, -item.exemplar.weight, item.exemplar.source_id))
    return scored[:k]
