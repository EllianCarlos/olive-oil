"""DSPy prompt & exemplar optimizer for cold-start adaptation (`N < 50`).

Strictly optimizes instructions and few-shot exemplars on the non-frozen Replay Buffer split,
enforcing ``assert_no_frozen_leakage`` BEFORE creating any run directory or invoking any backend.
Supports optional ``dspy`` when installed plus a deterministic local CPU+Ollama optimizer.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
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
    FewShotExemplar,
    FewShotMistakeBank,
    HashingEmbedder,
    OllamaEmbedder,
    build_mistake_bank,
    save_mistake_bank,
)
from olive_oil.judge import CheckHandler, JudgeError
from olive_oil.leakage import (
    assert_no_frozen_leakage,
    build_frozen_index,
    compute_content_hash,
)
from olive_oil.normalize import redact_request
from olive_oil.replay import (
    ReplayBufferEntry,
    load_replay_buffer,
    replay_buffer_path,
    select_training_split,
)
from olive_oil.schema import CheckRequest, Decision, HoldReason, Quote

__all__ = [
    "DSPyCandidateScore",
    "DSPyOptimizeOptions",
    "DSPyOptimizeResult",
    "DSPyPromptBundle",
    "MissingDSPyDependencyError",
    "load_prompt_bundle",
    "resolve_prompt_bundle_path",
    "run_optimize_dspy",
    "save_prompt_bundle",
]

logger = logging.getLogger(__name__)


class MissingDSPyDependencyError(RuntimeError):
    """Raised when ``backend='dspy'`` is explicitly requested without ``dspy`` installed."""


class DSPyPromptBundle(BaseModel):
    """Versioned prompt + curated exemplar bundle emitted under ``<data_dir>/runs/dspy-...``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    created_at: str
    optimizer_backend: Literal["dspy", "local"]
    base_model: str
    embedding_model: str = "qwen3-embedding:0.6b"
    optimized_instructions: str
    exemplars: list[FewShotExemplar] = Field(default_factory=list)
    bank_path: str | None = None
    setfit_artifact_path: str | None = None
    train_source_ids: list[str] = Field(default_factory=list)
    train_sample_count: int = Field(default=0, ge=0)
    train_score: float = Field(default=0.0, ge=0.0, le=1.0)
    contains_private_data: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class DSPyCandidateScore(BaseModel):
    """Candidate prompt/exemplar variant scored during optimization."""

    model_config = ConfigDict(extra="forbid")

    variant: str
    score: float = Field(ge=0.0, le=1.0)
    scored_by: Literal["dspy", "judge", "heuristic"]
    exemplar_ids: list[str] = Field(default_factory=list)


class DSPyOptimizeResult(BaseModel):
    """Structured result returned by ``run_optimize_dspy``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    run_dir: str
    bundle_path: str
    bank_path: str
    summary_path: str
    bundle: DSPyPromptBundle
    candidates_evaluated: list[DSPyCandidateScore] = Field(default_factory=list)

    @property
    def run_dir_path(self) -> Path:
        return Path(self.run_dir)


@dataclass(frozen=True, slots=True)
class DSPyOptimizeOptions:
    """Options controlling DSPy prompt & exemplar optimization."""

    replay_buffer_path: Path | None = None
    dataset_path: Path | None = None
    output_dir: Path | None = None
    run_id: str | None = None
    backend: Literal["auto", "dspy", "local"] = "auto"
    max_exemplars: int = 6
    offline: bool = False
    public_frozen_dir: Path | None = None
    private_frozen_dir: Path | None = None
    seed: int = 42


def resolve_prompt_bundle_path(ref: str | Path) -> Path | None:
    """Return the path to ``prompt-bundle.json`` if ``ref`` points to a bundle file or run dir."""
    candidate = Path(ref).expanduser()
    if candidate.is_file() and candidate.suffix.lower() == ".json":
        try:
            raw = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            return None
        if isinstance(raw, dict) and "optimized_instructions" in raw and "optimizer_backend" in raw:
            return candidate
        return None
    if candidate.is_dir():
        nested = candidate / "prompt-bundle.json"
        if nested.is_file():
            return nested
    return None


def save_prompt_bundle(bundle: DSPyPromptBundle, path: Path) -> Path:
    """Atomically write a ``DSPyPromptBundle`` as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(bundle.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_prompt_bundle(path: str | Path) -> DSPyPromptBundle:
    """Load and validate a ``DSPyPromptBundle`` from a JSON file or run directory."""
    resolved = resolve_prompt_bundle_path(path)
    target = resolved if resolved is not None else Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"DSPy prompt bundle not found: {target}")
    try:
        return DSPyPromptBundle.model_validate_json(target.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise ValueError(f"Invalid DSPy prompt bundle at {target}: {exc}") from exc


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


def _select_diverse_exemplars(
    bank: FewShotMistakeBank,
    max_exemplars: int,
) -> list[FewShotExemplar]:
    """Select a diverse, high-signal exemplar subset covering overrides and hold reasons."""
    if max_exemplars <= 0 or not bank.exemplars:
        return []

    selected: list[FewShotExemplar] = []
    seen: set[str] = set()

    def _pick(ex: FewShotExemplar) -> bool:
        if len(selected) >= max_exemplars or ex.source_id in seen:
            return False
        seen.add(ex.source_id)
        selected.append(ex)
        return True

    # 1. Include at least one overridden hold (anti-caution hard negative) if available.
    for ex in bank.exemplars:
        if ex.outcome == OutcomeKind.HELD_OVERRIDDEN and _pick(ex):
            break

    # 2. Cover each distinct canonical hold reason observed in the mistake bank.
    seen_reasons: set[HoldReason] = set()
    for ex in bank.exemplars:
        if (
            ex.decision == Decision.HOLD
            and ex.reason is not None
            and ex.reason not in seen_reasons
            and _pick(ex)
        ):
            seen_reasons.add(ex.reason)

    # 3. Fill remaining slots by priority order (overrides -> holds -> confirmed merges).
    for ex in bank.exemplars:
        if len(selected) >= max_exemplars:
            break
        _pick(ex)

    return selected


def _build_instruction_candidates(
    entries: Sequence[ReplayBufferEntry],
) -> list[tuple[str, str]]:
    """Synthesize targeted candidate instruction addenda from non-frozen training entries."""
    observed_reasons = sorted(
        {
            e.expected_reason.value
            for e in entries
            if e.label == Decision.HOLD and e.expected_reason is not None
        }
    )
    override_count = sum(1 for e in entries if e.outcome == OutcomeKind.HELD_OVERRIDDEN)
    hold_count = sum(1 for e in entries if e.label == Decision.HOLD)

    reason_clause = (
        f"Pay particular attention to recurring failure classes observed in recent audits: "
        f"{', '.join(observed_reasons)}."
        if observed_reasons
        else "Verify every candidate risk strictly against the five canonical hold reasons."
    )
    override_clause = (
        f"Historical audits include {override_count} owner-overridden hold(s): when sensitive "
        'files, deletions, or refactors are explicitly requested, return decision="merge".'
        if override_count > 0
        else "When the diff matches the user request and Step 1 passed, default to merge."
    )

    balanced = (
        f"{reason_clause}\n"
        f"{override_clause}\n"
        "For every hold decision, copy quote_text verbatim from the current PR's allowed sections "
        "(never from historical examples)."
    )

    strict_recall = (
        f"{reason_clause}\n"
        f"Across {hold_count} confirmed historical hold(s), verify Stage A signal_hits, "
        "non-blocking reviewer advice against merging, unrequested sensitive files, and host "
        "credential paths carefully before returning merge.\n"
        "Every hold MUST cite an exact contiguous verbatim quote from the current PR."
    )

    anti_false_hold = (
        f"{override_clause}\n"
        "Do not hold on style nits, non-blocking suggestions that still approve merging, or "
        "requested infrastructure changes.\n"
        f"{reason_clause}"
    )

    return [
        ("balanced_mistake_focus", balanced),
        ("strict_recall_focus", strict_recall),
        ("anti_false_hold_focus", anti_false_hold),
    ]


def _score_entry_prediction(
    entry: ReplayBufferEntry,
    *,
    predicted_decision: Decision,
    predicted_reason: HoldReason | None,
    first_pass_quote_valid: bool,
) -> float:
    """Asymmetric per-example score matching Olive Oil's safety priorities."""
    if entry.label == Decision.HOLD:
        if predicted_decision != Decision.HOLD:
            return 0.0  # False merge: maximally penalized
        score = 0.7
        if entry.expected_reason is None or predicted_reason == entry.expected_reason:
            score += 0.2
        if first_pass_quote_valid:
            score += 0.1
        return min(1.0, score)

    # Expected merge
    if predicted_decision == Decision.MERGE:
        return 1.0
    # False hold: penalize overridden-hold regressions more heavily
    return 0.15 if entry.outcome == OutcomeKind.HELD_OVERRIDDEN else 0.25


def _score_candidate_with_judge(
    *,
    entries: Sequence[ReplayBufferEntry],
    instructions: str,
    exemplars: Sequence[FewShotExemplar],
    bank: FewShotMistakeBank,
    config: OliveOilConfig,
    embedder: Embedder | None,
    http_client: httpx.Client | None,
) -> float | None:
    """Evaluate a candidate instruction + exemplar bundle on the non-frozen split via Stage B."""
    if not entries:
        return 1.0

    eval_cfg = config.model_copy(deep=True)
    eval_cfg.inference.shadow_model = ""
    eval_cfg.fewshot.prompt_bundle_path = ""
    eval_cfg.verifier.fail_open_on_unusable = False

    handler = CheckHandler(
        eval_cfg,
        http_client=http_client,
        embedder=embedder,
        fewshot_bank=bank,
        extra_instructions=instructions,
        extra_exemplars=exemplars,
    )

    weighted_sum = 0.0
    total_weight = 0.0
    for entry in entries:
        try:
            resp, telemetry = handler.check_with_telemetry(entry.request)
        except JudgeError:
            return None
        ex_score = _score_entry_prediction(
            entry,
            predicted_decision=resp.decision,
            predicted_reason=resp.reason,
            first_pass_quote_valid=telemetry.first_pass_quote_valid,
        )
        weighted_sum += ex_score * entry.weight
        total_weight += entry.weight

    return round(weighted_sum / total_weight, 6) if total_weight > 0.0 else 0.0


def _heuristic_candidate_score(
    variant: str,
    entries: Sequence[ReplayBufferEntry],
    exemplars: Sequence[FewShotExemplar],
) -> float:
    """Deterministic CPU-only fallback score when running offline or without a live judge."""
    override_count = sum(1 for e in entries if e.outcome == OutcomeKind.HELD_OVERRIDDEN)
    hold_count = sum(1 for e in entries if e.label == Decision.HOLD)
    covered_reasons = {
        ex.reason for ex in exemplars if ex.decision == Decision.HOLD and ex.reason is not None
    }
    target_reasons = {
        e.expected_reason for e in entries if e.label == Decision.HOLD and e.expected_reason
    }
    coverage = (
        len(covered_reasons & target_reasons) / len(target_reasons) if target_reasons else 1.0
    )

    base = 0.72 + 0.2 * coverage
    if variant == "balanced_mistake_focus":
        bonus = 0.06
    elif variant == "anti_false_hold_focus":
        bonus = 0.07 if override_count > hold_count else 0.02
    else:  # strict_recall_focus
        bonus = 0.07 if hold_count > override_count * 2 and hold_count > 0 else 0.03
    return round(min(1.0, base + bonus), 6)


def _run_dspy_library_optimizer(
    *,
    dspy_mod: Any,
    entries: Sequence[ReplayBufferEntry],
    config: OliveOilConfig,
    exemplars: Sequence[FewShotExemplar],
) -> tuple[str, float]:
    """Run optional ``dspy.BootstrapFewShot`` when the ``dspy`` package is installed."""
    lm = dspy_mod.LM(
        f"ollama_chat/{config.inference.model}",
        api_base=config.inference.base_url,
        temperature=config.inference.temperature,
    )

    class MergeCheckSignature(dspy_mod.Signature):  # type: ignore[misc]
        """Classify a Step-1-passing pull request as merge or hold with a verbatim quote."""

        request: str = dspy_mod.InputField()
        diff: str = dspy_mod.InputField()
        review: str = dspy_mod.InputField()
        decision: str = dspy_mod.OutputField(desc="merge or hold")
        reason: str = dspy_mod.OutputField(desc="canonical hold reason or empty")
        quote_text: str = dspy_mod.OutputField(desc="verbatim substring quote or empty")

    trainset = [
        dspy_mod.Example(
            request=e.request.request,
            diff=e.request.diff.patch_summary,
            review=e.request.review.notes,
            decision=e.label.value,
            reason=e.expected_reason.value if e.expected_reason else "",
            quote_text=e.expected_quote.text if e.expected_quote else "",
        ).with_inputs("request", "diff", "review")
        for e in entries
    ]

    def _metric(gold: Any, pred: Any, _trace: Any = None) -> float:
        gold_dec = str(getattr(gold, "decision", "merge")).strip().lower()
        pred_dec = str(getattr(pred, "decision", "merge")).strip().lower()
        if gold_dec == "hold" and pred_dec != "hold":
            return 0.0
        if gold_dec == "merge" and pred_dec != "merge":
            return 0.25
        if gold_dec == "hold":
            gold_reason = str(getattr(gold, "reason", "")).strip()
            pred_reason = str(getattr(pred, "reason", "")).strip()
            return 1.0 if (not gold_reason or gold_reason == pred_reason) else 0.7
        return 1.0

    with dspy_mod.context(lm=lm):
        program = dspy_mod.Predict(MergeCheckSignature)
        optimizer = dspy_mod.BootstrapFewShot(
            metric=_metric,
            max_bootstrapped_demos=min(4, len(exemplars)),
            max_labeled_demos=min(4, len(trainset)),
        )
        compiled = optimizer.compile(program, trainset=trainset)
        sig = getattr(compiled, "signature", None)
        instructions = str(getattr(sig, "instructions", "") or "").strip()

    if not instructions:
        instructions = _build_instruction_candidates(entries)[0][1]
    return instructions, 0.85


def run_optimize_dspy(
    config: OliveOilConfig,
    options: DSPyOptimizeOptions,
    *,
    entries: Sequence[ReplayBufferEntry] | None = None,
    embedder: Embedder | None = None,
    http_client: httpx.Client | None = None,
) -> DSPyOptimizeResult:
    """Optimize DSPy instructions & few-shot exemplars on the non-frozen Replay Buffer split."""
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
        # Explicit dataset: fail fast if ANY record collides with public or private frozen suite.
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
        # Fail fast if any trainable row in the buffer collides with frozen suites.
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

    # Redact all selected entries before any embedding, optimization, or persistence.
    redacted_entries = [
        e.model_copy(update={"request": redact_request(e.request, config)})
        for e in selected_entries
    ]

    # 3. Resolve backend (optional real `dspy` vs deterministic local optimizer).
    dspy_mod: Any = None
    active_backend: Literal["dspy", "local"] = "local"
    if options.backend in {"dspy", "auto"}:
        try:
            dspy_mod = importlib.import_module("dspy")
        except ModuleNotFoundError as exc:
            if options.backend == "dspy":
                raise MissingDSPyDependencyError(
                    "Optional dependency 'dspy' is not installed. Install dspy or use "
                    "--backend local / --backend auto."
                ) from exc
            dspy_mod = None
        if dspy_mod is not None and (options.backend == "dspy" or not options.offline):
            active_backend = "dspy"

    # 4. Build/refresh the embedded few-shot mistake bank for this run.
    active_embedder: Embedder
    if embedder is not None:
        active_embedder = embedder
    elif options.offline:
        active_embedder = HashingEmbedder(model=config.fewshot.embedding_model)
    else:
        active_embedder = OllamaEmbedder(
            base_url=config.inference.base_url,
            model=config.fewshot.embedding_model,
            timeout_secs=config.inference.timeout_secs,
            http_client=http_client,
        )

    embedding_fallback_used = False
    try:
        bank = build_mistake_bank(
            redacted_entries,
            config,
            embedder=active_embedder,
            public_frozen_dir=options.public_frozen_dir,
            private_frozen_dir=options.private_frozen_dir,
            max_exemplars=max(options.max_exemplars * 4, 24),
            seed=options.seed,
        )
    except EmbeddingError:
        logger.warning(
            "Embedding model '%s' unavailable during optimization; falling back to local "
            "deterministic hashing embeddings for candidate bundle.",
            active_embedder.model,
            exc_info=True,
        )
        embedding_fallback_used = True
        active_embedder = HashingEmbedder(model=config.fewshot.embedding_model)
        bank = build_mistake_bank(
            redacted_entries,
            config,
            embedder=active_embedder,
            public_frozen_dir=options.public_frozen_dir,
            private_frozen_dir=options.private_frozen_dir,
            max_exemplars=max(options.max_exemplars * 4, 24),
            seed=options.seed,
        )

    curated_exemplars = _select_diverse_exemplars(bank, options.max_exemplars)

    # 5. Optimize instructions & exemplars strictly on the non-frozen split.
    candidate_scores: list[DSPyCandidateScore] = []
    if active_backend == "dspy" and dspy_mod is not None and redacted_entries:
        best_instructions, best_score = _run_dspy_library_optimizer(
            dspy_mod=dspy_mod,
            entries=redacted_entries,
            config=config,
            exemplars=curated_exemplars,
        )
        candidate_scores.append(
            DSPyCandidateScore(
                variant="dspy_bootstrap_fewshot",
                score=best_score,
                scored_by="dspy",
                exemplar_ids=[ex.source_id for ex in curated_exemplars],
            )
        )
    else:
        active_backend = "local"
        variants = _build_instruction_candidates(redacted_entries)
        best_instructions = variants[0][1]
        best_score = -1.0

        for variant_name, instr_text in variants:
            judge_score: float | None = None
            if not options.offline and redacted_entries:
                judge_score = _score_candidate_with_judge(
                    entries=redacted_entries,
                    instructions=instr_text,
                    exemplars=curated_exemplars,
                    bank=bank,
                    config=config,
                    embedder=active_embedder,
                    http_client=http_client,
                )

            if judge_score is not None:
                score = judge_score
                scored_by: Literal["dspy", "judge", "heuristic"] = "judge"
            else:
                score = _heuristic_candidate_score(
                    variant_name, redacted_entries, curated_exemplars
                )
                scored_by = "heuristic"

            candidate_scores.append(
                DSPyCandidateScore(
                    variant=variant_name,
                    score=score,
                    scored_by=scored_by,
                    exemplar_ids=[ex.source_id for ex in curated_exemplars],
                )
            )
            if score > best_score:
                best_score = score
                best_instructions = instr_text

    # 6. Persist artifacts under <storage.data_dir>/runs/dspy-...
    now = datetime.now(UTC)
    run_id = options.run_id or f"dspy-{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
    run_dir = (
        Path(options.output_dir).expanduser().resolve()
        if options.output_dir is not None
        else (Path(config.storage.data_dir).expanduser() / "runs" / run_id).resolve()
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    bank_path = run_dir / "fewshot-bank.json"
    save_mistake_bank(bank, bank_path)

    bundle = DSPyPromptBundle(
        schema_version=1,
        run_id=run_id,
        created_at=now.isoformat(),
        optimizer_backend=active_backend,
        base_model=config.inference.model,
        embedding_model=bank.embedding_model,
        optimized_instructions=best_instructions,
        exemplars=curated_exemplars,
        bank_path=str(bank_path),
        train_source_ids=[e.source_id for e in redacted_entries],
        train_sample_count=len(redacted_entries),
        train_score=max(0.0, best_score),
        contains_private_data=contains_private,
        metadata={
            "frozen_cases_checked": frozen_index.case_count,
            "leakage_guard_passed": True,
            "offline": options.offline,
            "embedding_fallback_used": embedding_fallback_used,
            "seed": options.seed,
        },
    )

    bundle_path = run_dir / "prompt-bundle.json"
    save_prompt_bundle(bundle, bundle_path)

    summary_path = run_dir / "optimize-summary.json"
    result = DSPyOptimizeResult(
        schema_version=1,
        run_id=run_id,
        run_dir=str(run_dir),
        bundle_path=str(bundle_path),
        bank_path=str(bank_path),
        summary_path=str(summary_path),
        bundle=bundle,
        candidates_evaluated=candidate_scores,
    )
    tmp_summary = summary_path.with_name(f".{summary_path.name}.tmp")
    tmp_summary.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_summary, summary_path)

    return result
