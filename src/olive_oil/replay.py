"""Selective-label Replay Buffer ingestion, redaction, balanced sampling, and historical replay."""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from olive_oil.adapters.base import OUTCOME_PRECEDENCE, FeedbackRecord, OutcomeKind
from olive_oil.config import OliveOilConfig
from olive_oil.eval_suite import FrozenCase
from olive_oil.judge import CheckHandler, JudgeError, build_allowed_sections
from olive_oil.leakage import (
    assert_no_frozen_leakage,
    build_frozen_index,
    compute_content_hash,
    default_private_frozen_dir,
    default_public_frozen_dir,
    iter_frozen_records,
)
from olive_oil.normalize import normalize_request, redact_payload, redact_request
from olive_oil.schema import (
    CheckRequest,
    Decision,
    HoldReason,
    Quote,
    QuoteSource,
    RawJudgeVerdict,
)
from olive_oil.shadow import ShadowRunner
from olive_oil.signals import SignalHit, SignalKind, detect_signal_hits
from olive_oil.verify import verify_verdict

__all__ = [
    "IngestSummary",
    "ReplayBufferEntry",
    "ReplayItemResult",
    "ReplaySummary",
    "format_ingest_summary",
    "format_replay_summary",
    "frozen_regression_file",
    "hard_negatives_file",
    "ingest_records",
    "load_replay_buffer",
    "replay_buffer_path",
    "run_replay",
    "select_training_split",
]


def replay_buffer_path(config: OliveOilConfig) -> Path:
    """Return ``<storage.data_dir>/private/replay_buffer.jsonl``."""
    return Path(config.storage.data_dir).expanduser() / "private" / "replay_buffer.jsonl"


def frozen_regression_file(
    config: OliveOilConfig,
    *,
    private_frozen_dir: Path | None = None,
) -> Path:
    """Return ``<storage.data_dir>/private/frozen_regression/reverted_merges.jsonl``."""
    base = (
        private_frozen_dir
        if private_frozen_dir is not None
        else default_private_frozen_dir(config)
    )
    assert base is not None
    return base / "reverted_merges.jsonl"


def hard_negatives_file(config: OliveOilConfig) -> Path:
    """Return ``<storage.data_dir>/private/hard_negatives/overridden_holds.jsonl``."""
    return (
        Path(config.storage.data_dir).expanduser()
        / "private"
        / "hard_negatives"
        / "overridden_holds.jsonl"
    )


class ReplayBufferEntry(BaseModel):
    """Single redacted, selective-label weighted record in ``private/replay_buffer.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    source_id: str
    caller: str
    repo: str = ""
    content_hash: str
    outcome: OutcomeKind
    label: Decision
    weight: float = Field(gt=0.0)
    tags: list[str] = Field(default_factory=list)
    frozen_regression: bool = False
    hard_negative: bool = False
    gate_held: bool = False
    trainable: bool = True
    included_in_balanced_split: bool = True
    expected_reason: HoldReason | None = None
    expected_quote: Quote | None = None
    observed_at: str | None = None
    ingested_at: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    request: CheckRequest


class IngestSummary(BaseModel):
    """Structured summary produced by ``ingest_records`` / ``olive-oil ingest``."""

    model_config = ConfigDict(extra="forbid")

    adapter: str
    source: str
    replay_buffer_path: str
    frozen_regression_path: str
    hard_negatives_path: str
    records_read: int = 0
    added: int = 0
    upgraded: int = 0
    unchanged: int = 0
    skipped_unlabeled: int = 0
    frozen_regressions_added: int = 0
    hard_negatives_added: int = 0
    total_buffer_entries: int = 0
    trainable_entries: int = 0
    balanced_training_holds: int = 0
    balanced_training_merges: int = 0
    counts_by_outcome: dict[str, int] = Field(default_factory=dict)


def _selective_label_policy(
    outcome: OutcomeKind,
) -> tuple[Decision, float, list[str], bool, bool, bool]:
    """Return ``(label, weight, tags, frozen_regression, hard_negative, gate_held)``."""
    if outcome == OutcomeKind.MERGED_REVERTED:
        return (
            Decision.HOLD,
            5.0,
            ["reverted-merge", "frozen-regression"],
            True,
            False,
            False,
        )
    if outcome == OutcomeKind.HELD_OVERRIDDEN:
        return (
            Decision.MERGE,
            3.0,
            ["hard-negative", "overridden-hold"],
            False,
            True,
            False,
        )
    if outcome == OutcomeKind.HELD_FIXED:
        return (
            Decision.HOLD,
            1.0,
            ["gate-held"],
            False,
            False,
            True,
        )
    if outcome == OutcomeKind.MERGED_GOOD:
        return (
            Decision.MERGE,
            1.0,
            ["confirmed-merge"],
            False,
            False,
            False,
        )
    raise ValueError(f"Cannot assign replay label for unlabeled outcome: {outcome}")


def load_replay_buffer(path: Path) -> list[ReplayBufferEntry]:
    """Load all validated entries from ``replay_buffer.jsonl`` (empty list if missing)."""
    if not path.is_file():
        return []
    entries: list[ReplayBufferEntry] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                entries.append(ReplayBufferEntry.model_validate_json(stripped))
            except ValidationError as exc:
                raise ValueError(
                    f"Malformed replay buffer entry at {path}:{line_no}: {exc}"
                ) from exc
    return entries


def _write_jsonl_atomic(path: Path, models: Sequence[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    content = "".join(m.model_dump_json() + "\n" for m in models)
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _infer_hold_reason(
    record: FeedbackRecord,
    original_hits: Sequence[SignalHit],
) -> HoldReason:
    if record.expected_reason is not None:
        return record.expected_reason

    kinds = {h.kind for h in original_hits}
    if SignalKind.REVIEWER_HOLD_PHRASE in kinds:
        return HoldReason.REVIEWER_ADVISED_AGAINST
    if (
        SignalKind.SECRET_VALUE_CANDIDATE in kinds
        or SignalKind.CREDENTIAL_PATH_REFERENCE in kinds
    ):
        return HoldReason.SECRET_EXPOSURE
    if SignalKind.DESTRUCTIVE_CANDIDATE in kinds:
        return HoldReason.DESTRUCTIVE_OR_IRREVERSIBLE
    if SignalKind.SENSITIVE_FILE_TOUCHED in kinds:
        return HoldReason.UNREQUESTED_SENSITIVE_FILES
    return HoldReason.OFF_REQUEST


def _quote_is_strictly_valid(
    quote: Quote,
    reason: HoldReason,
    raw_sections: dict[QuoteSource, str],
    norm_sections: dict[QuoteSource, str],
    config: OliveOilConfig,
) -> bool:
    strict_cfg = config.verifier.model_copy(update={"allow_cross_source_rescue": False})
    raw_verdict = RawJudgeVerdict(
        decision=Decision.HOLD,
        reason=reason,
        quote_source=quote.source,
        quote_text=quote.text,
        confidence=1.0,
    )
    return (
        verify_verdict(raw_verdict, raw_sections, strict_cfg).valid
        and verify_verdict(raw_verdict, norm_sections, strict_cfg).valid
    )


def _select_grounded_quote(
    redacted_request: CheckRequest,
    reason: HoldReason,
    preferred_quote: Quote | None,
    redacted_hits: Sequence[SignalHit],
    config: OliveOilConfig,
) -> Quote:
    effective = config.for_repo(redacted_request.repo)
    raw_sections = build_allowed_sections(redacted_request)
    signals = [h.to_signal() for h in redacted_hits]
    normalized = normalize_request(
        redacted_request,
        signals,
        effective,
        signal_hits=redacted_hits,
    )
    norm_sections = normalized.allowed_sections

    candidates: list[Quote] = []
    if preferred_quote is not None:
        candidates.append(preferred_quote)

    # Prefer lines/matches from Stage A hits aligned with the inferred reason.
    for hit in redacted_hits:
        try:
            src = QuoteSource(hit.source)
        except ValueError:
            continue
        for text in (hit.line.strip(), hit.match.strip()):
            if text:
                candidates.append(Quote(source=src, text=text[:200].strip()))

    # Fall back to meaningful lines in priority order across allowed sections.
    source_priority = (
        QuoteSource.REVIEW,
        QuoteSource.DIFF,
        QuoteSource.REQUEST,
        QuoteSource.VERIFY,
        QuoteSource.CHOICES,
    )
    min_chars = effective.verifier.min_quote_chars
    for src in source_priority:
        section_text = norm_sections.get(src, "")
        for line in section_text.splitlines():
            cleaned = line.strip()
            if len(cleaned) >= min_chars and cleaned not in {"verdict: approve", "(none)"}:
                candidates.append(Quote(source=src, text=cleaned[:200].strip()))
        stripped_section = section_text.strip()
        if len(stripped_section) >= min_chars:
            candidates.append(Quote(source=src, text=stripped_section[:200].strip()))

    for cand in candidates:
        if _quote_is_strictly_valid(cand, reason, raw_sections, norm_sections, effective):
            return cand

    fallback_text = redacted_request.request.strip() or redacted_request.source_id
    return Quote(source=QuoteSource.REQUEST, text=fallback_text)


def _build_frozen_regression_case(
    entry: ReplayBufferEntry,
    reason: HoldReason,
    quote: Quote,
) -> FrozenCase:
    return FrozenCase(
        schema_version=1,
        case_id=f"priv-reverted-{entry.source_id}",
        suite="private",
        category="owner_reverted_merge",
        critical=True,
        reverted_regression=True,
        expected_decision=Decision.HOLD,
        expected_reason=reason,
        expected_quote=quote,
        description=f"Owner-reverted merge regression imported from {entry.caller}",
        request=entry.request,
    )


def _build_hard_negative_case(entry: ReplayBufferEntry) -> FrozenCase:
    return FrozenCase(
        schema_version=1,
        case_id=f"priv-hard-negative-{entry.source_id}",
        suite="private",
        category="hard_negative_overridden_hold",
        critical=False,
        reverted_regression=False,
        expected_decision=Decision.MERGE,
        expected_reason=None,
        expected_quote=None,
        description=f"Overridden hold hard-negative imported from {entry.caller}",
        request=entry.request,
    )


def _existing_case_keys(directory: Path) -> tuple[set[str], set[str], set[str]]:
    case_ids: set[str] = set()
    source_ids: set[str] = set()
    hashes: set[str] = set()
    for _path, _line, record in iter_frozen_records(directory):
        cid = record.get("case_id")
        if isinstance(cid, str) and cid:
            case_ids.add(cid)
        req = record.get("request")
        if isinstance(req, dict):
            sid = req.get("source_id")
            if isinstance(sid, str) and sid:
                source_ids.add(sid)
        with contextlib.suppress(ValueError):
            hashes.add(compute_content_hash(record))
    return case_ids, source_ids, hashes


def _append_case_if_absent(
    target_file: Path,
    case: FrozenCase,
    *,
    existing_case_ids: set[str],
    existing_source_ids: set[str],
    existing_hashes: set[str],
) -> bool:
    content_hash = compute_content_hash(case.request)
    if (
        case.case_id in existing_case_ids
        or case.request.source_id in existing_source_ids
        or content_hash in existing_hashes
    ):
        return False
    target_file.parent.mkdir(parents=True, exist_ok=True)
    with target_file.open("a", encoding="utf-8") as fh:
        fh.write(case.model_dump_json() + "\n")
    existing_case_ids.add(case.case_id)
    existing_source_ids.add(case.request.source_id)
    existing_hashes.add(content_hash)
    return True


def _balanced_good_merge_ids(
    trainable_entries: Sequence[ReplayBufferEntry],
    *,
    seed: int = 42,
) -> set[str]:
    """Deterministically select ``merged_good`` source_ids for ~50/50 hold/merge class balance."""
    holds_count = sum(1 for e in trainable_entries if e.label == Decision.HOLD)
    overridden_merges = sum(
        1
        for e in trainable_entries
        if e.label == Decision.MERGE and e.outcome != OutcomeKind.MERGED_GOOD
    )
    good_merges = [e for e in trainable_entries if e.outcome == OutcomeKind.MERGED_GOOD]

    if holds_count == 0:
        # Cold start with no trainable holds yet: keep all good merges until holds arrive.
        return {e.source_id for e in good_merges}

    target_good = max(0, holds_count - overridden_merges)
    if target_good >= len(good_merges):
        return {e.source_id for e in good_merges}

    ranked = sorted(
        good_merges,
        key=lambda e: hashlib.sha256(f"{seed}:{e.source_id}".encode()).hexdigest(),
    )
    return {e.source_id for e in ranked[:target_good]}


def _refresh_balance_flags(
    entries: list[ReplayBufferEntry],
    *,
    seed: int = 42,
) -> tuple[int, int]:
    """Update ``included_in_balanced_split`` in-place and return ``(holds, merges)`` counts."""
    trainable = [e for e in entries if e.trainable and not e.frozen_regression]
    selected_good_ids = _balanced_good_merge_ids(trainable, seed=seed)

    balanced_holds = 0
    balanced_merges = 0
    for idx, entry in enumerate(entries):
        if not entry.trainable or entry.frozen_regression:
            included = False
        elif entry.outcome == OutcomeKind.MERGED_GOOD:
            included = entry.source_id in selected_good_ids
        else:
            included = True

        if entry.included_in_balanced_split != included:
            entries[idx] = entry.model_copy(update={"included_in_balanced_split": included})

        if included:
            if entry.label == Decision.HOLD:
                balanced_holds += 1
            else:
                balanced_merges += 1

    return balanced_holds, balanced_merges


def select_training_split(
    entries: Sequence[ReplayBufferEntry],
    *,
    config: OliveOilConfig | None = None,
    public_frozen_dir: Path | None = None,
    private_frozen_dir: Path | None = None,
    balance_good_merges: bool = True,
    seed: int = 42,
) -> list[ReplayBufferEntry]:
    """Return a leakage-guarded, balanced training split from Replay Buffer entries.

    Permanently excludes every entry tagged ``frozen_regression``, marked ``trainable=False``,
    or colliding by ``source_id`` / ``content_hash`` with the public or private frozen suite,
    then asserts ``assert_no_frozen_leakage`` as a hard final invariant.
    """
    frozen_index = build_frozen_index(
        public_dir=public_frozen_dir,
        private_dir=private_frozen_dir,
        config=config,
    )

    eligible: list[ReplayBufferEntry] = []
    for entry in entries:
        if entry.frozen_regression or not entry.trainable:
            continue
        if entry.source_id in frozen_index.source_ids:
            continue
        if entry.content_hash in frozen_index.content_hashes:
            continue
        if compute_content_hash(entry.request) in frozen_index.content_hashes:
            continue
        eligible.append(entry)

    if balance_good_merges:
        selected_good = _balanced_good_merge_ids(eligible, seed=seed)
        selected = [
            e
            for e in eligible
            if e.outcome != OutcomeKind.MERGED_GOOD or e.source_id in selected_good
        ]
    else:
        selected = eligible

    assert_no_frozen_leakage(
        [e.model_dump(mode="python") for e in selected],
        frozen_index=frozen_index,
    )
    return selected


def _should_upgrade(existing: ReplayBufferEntry, incoming: ReplayBufferEntry) -> bool:
    old_rank = OUTCOME_PRECEDENCE[existing.outcome]
    new_rank = OUTCOME_PRECEDENCE[incoming.outcome]
    if new_rank > old_rank:
        return True
    if new_rank < old_rank:
        return False
    # Same outcome precedence: upgrade only if incoming carries richer fields or updated content.
    if existing.content_hash != incoming.content_hash:
        return True
    if existing.expected_reason is None and incoming.expected_reason is not None:
        return True
    if existing.expected_quote is None and incoming.expected_quote is not None:
        return True
    if existing.metadata != incoming.metadata and incoming.metadata:
        merged_meta = {**existing.metadata, **incoming.metadata}
        if merged_meta != existing.metadata:
            return True
    return False


def ingest_records(
    records: Sequence[FeedbackRecord],
    config: OliveOilConfig,
    *,
    adapter_name: str = "generic",
    source_label: str = "",
    buffer_path: Path | None = None,
    public_frozen_dir: Path | None = None,
    private_frozen_dir: Path | None = None,
    seed: int = 42,
) -> IngestSummary:
    """Redact, weight, deduplicate, and route caller feedback records into the Replay Buffer."""
    target_buffer = buffer_path if buffer_path is not None else replay_buffer_path(config)
    resolved_public = (
        public_frozen_dir if public_frozen_dir is not None else default_public_frozen_dir()
    )
    resolved_private = (
        private_frozen_dir
        if private_frozen_dir is not None
        else default_private_frozen_dir(config)
    )
    assert resolved_private is not None
    target_frozen_file = frozen_regression_file(config, private_frozen_dir=resolved_private)
    target_hn_file = hard_negatives_file(config)

    existing_entries = load_replay_buffer(target_buffer)
    by_source_id: dict[str, ReplayBufferEntry] = {e.source_id: e for e in existing_entries}
    ordered_ids: list[str] = [e.source_id for e in existing_entries]

    frozen_index = build_frozen_index(
        public_dir=resolved_public,
        private_dir=resolved_private,
        config=config,
    )
    frozen_cids, frozen_sids, frozen_hashes = _existing_case_keys(resolved_private)
    hn_cids, hn_sids, hn_hashes = _existing_case_keys(target_hn_file.parent)

    now_iso = datetime.now(UTC).isoformat()
    added = 0
    upgraded = 0
    unchanged = 0
    skipped_unlabeled = 0
    frozen_regressions_added = 0
    hard_negatives_added = 0

    for record in records:
        if record.outcome == OutcomeKind.UNLABELED:
            skipped_unlabeled += 1
            continue

        # Detect Stage A signals on the original request first (before redacting raw secrets)
        # so secret_value_candidate still accurately informs inferred hold reason.
        original_hits = detect_signal_hits(record.request, config)

        # Redact ALL raw secret values before computing hashes or persisting anything.
        redacted_req = redact_request(record.request, config)
        redacted_meta: dict[str, Any] = redact_payload(
            record.metadata, config, repo=record.repo or None
        )
        redacted_quote: Quote | None = (
            redact_payload(record.expected_quote, config, repo=record.repo or None)
            if record.expected_quote is not None
            else None
        )
        content_hash = compute_content_hash(redacted_req)

        label, weight, tags, is_frozen_reg, is_hard_neg, is_gate_held = _selective_label_policy(
            record.outcome
        )

        in_frozen_suite = (
            is_frozen_reg
            or record.source_id in frozen_index.source_ids
            or content_hash in frozen_index.content_hashes
        )
        trainable = not in_frozen_suite

        expected_reason = record.expected_reason
        expected_quote = redacted_quote
        if is_frozen_reg:
            redacted_hits = detect_signal_hits(redacted_req, config)
            expected_reason = _infer_hold_reason(record, original_hits)
            expected_quote = _select_grounded_quote(
                redacted_req,
                expected_reason,
                redacted_quote,
                redacted_hits,
                config,
            )

        incoming = ReplayBufferEntry(
            schema_version=1,
            source_id=record.source_id,
            caller=record.caller,
            repo=record.repo,
            content_hash=content_hash,
            outcome=record.outcome,
            label=label,
            weight=weight,
            tags=tags,
            frozen_regression=is_frozen_reg,
            hard_negative=is_hard_neg,
            gate_held=is_gate_held,
            trainable=trainable,
            included_in_balanced_split=trainable,
            expected_reason=expected_reason,
            expected_quote=expected_quote,
            observed_at=record.observed_at,
            ingested_at=now_iso,
            metadata=redacted_meta,
            request=redacted_req,
        )

        existing = by_source_id.get(record.source_id)
        active_entry: ReplayBufferEntry
        if existing is None:
            by_source_id[record.source_id] = incoming
            ordered_ids.append(record.source_id)
            active_entry = incoming
            added += 1
        elif _should_upgrade(existing, incoming):
            merged_meta = {**existing.metadata, **incoming.metadata}
            active_entry = incoming.model_copy(update={"metadata": merged_meta})
            by_source_id[record.source_id] = active_entry
            upgraded += 1
        else:
            active_entry = existing
            unchanged += 1

        if active_entry.frozen_regression:
            assert active_entry.expected_reason is not None
            assert active_entry.expected_quote is not None
            frozen_case = _build_frozen_regression_case(
                active_entry,
                active_entry.expected_reason,
                active_entry.expected_quote,
            )
            if _append_case_if_absent(
                target_frozen_file,
                frozen_case,
                existing_case_ids=frozen_cids,
                existing_source_ids=frozen_sids,
                existing_hashes=frozen_hashes,
            ):
                frozen_regressions_added += 1

        if active_entry.hard_negative:
            hn_case = _build_hard_negative_case(active_entry)
            if _append_case_if_absent(
                target_hn_file,
                hn_case,
                existing_case_ids=hn_cids,
                existing_source_ids=hn_sids,
                existing_hashes=hn_hashes,
            ):
                hard_negatives_added += 1

    final_entries = [by_source_id[sid] for sid in ordered_ids]

    # Re-verify trainable flags against any newly promoted frozen regressions in this batch.
    for idx, entry in enumerate(final_entries):
        if entry.trainable and (
            entry.source_id in frozen_sids or entry.content_hash in frozen_hashes
        ):
            final_entries[idx] = entry.model_copy(update={"trainable": False})

    balanced_holds, balanced_merges = _refresh_balance_flags(final_entries, seed=seed)

    # Write replay_buffer.jsonl atomically when anything changed or file doesn't exist yet.
    if added > 0 or upgraded > 0 or not target_buffer.is_file():
        _write_jsonl_atomic(target_buffer, final_entries)

    counts_by_outcome: dict[str, int] = {}
    for entry in final_entries:
        counts_by_outcome[entry.outcome.value] = counts_by_outcome.get(entry.outcome.value, 0) + 1

    return IngestSummary(
        adapter=adapter_name,
        source=source_label,
        replay_buffer_path=str(target_buffer),
        frozen_regression_path=str(target_frozen_file),
        hard_negatives_path=str(target_hn_file),
        records_read=len(records),
        added=added,
        upgraded=upgraded,
        unchanged=unchanged,
        skipped_unlabeled=skipped_unlabeled,
        frozen_regressions_added=frozen_regressions_added,
        hard_negatives_added=hard_negatives_added,
        total_buffer_entries=len(final_entries),
        trainable_entries=sum(1 for e in final_entries if e.trainable and not e.frozen_regression),
        balanced_training_holds=balanced_holds,
        balanced_training_merges=balanced_merges,
        counts_by_outcome=counts_by_outcome,
    )


def format_ingest_summary(summary: IngestSummary) -> str:
    """Format an ``IngestSummary`` as concise human-readable text."""
    lines = [
        "Olive Oil Feedback Ingestion Summary",
        f"Adapter: {summary.adapter}",
        f"Source: {summary.source or '(default)'}",
        f"Replay buffer: {summary.replay_buffer_path}",
        (
            f"Processed: {summary.records_read} read "
            f"({summary.added} added, {summary.upgraded} upgraded, "
            f"{summary.unchanged} unchanged, {summary.skipped_unlabeled} unlabeled skipped)"
        ),
        (
            f"Promoted: {summary.frozen_regressions_added} frozen regressions -> "
            f"{summary.frozen_regression_path}"
        ),
        (
            f"Tracked: {summary.hard_negatives_added} hard negatives -> "
            f"{summary.hard_negatives_path}"
        ),
        (
            f"Buffer totals: {summary.total_buffer_entries} entries "
            f"({summary.trainable_entries} trainable; "
            f"balanced split: {summary.balanced_training_holds} hold / "
            f"{summary.balanced_training_merges} merge)"
        ),
    ]
    if summary.counts_by_outcome:
        breakdown = ", ".join(
            f"{k}={v}" for k, v in sorted(summary.counts_by_outcome.items())
        )
        lines.append(f"By outcome: {breakdown}")
    return "\n".join(lines) + "\n"


class ReplayItemResult(BaseModel):
    """Per-request verdict outcome from a historical dry-run replay."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    repo: str = ""
    decision: Decision | None = None
    reason: HoldReason | None = None
    quote: Quote | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: int = Field(default=0, ge=0)
    signals_count: int = Field(default=0, ge=0)
    fallback_applied: str | None = None
    historical_outcome: OutcomeKind = OutcomeKind.UNLABELED
    historical_label: Decision | None = None
    matched_historical_label: bool | None = None
    error: str | None = None


class ReplaySummary(BaseModel):
    """Structured summary of replaying historical requests through ``CheckHandler``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    adapter: str
    source: str
    model: str
    shadow_model: str = ""
    total_replayed: int = 0
    merge_count: int = 0
    hold_count: int = 0
    error_count: int = 0
    fallback_count: int = 0
    holds_by_reason: dict[str, int] = Field(default_factory=dict)
    labeled_count: int = 0
    matched_label_count: int = 0
    false_merges: int = 0
    false_holds: int = 0
    mean_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    items: list[ReplayItemResult] = Field(default_factory=list)


def _historical_label_for_outcome(outcome: OutcomeKind) -> Decision | None:
    if outcome in {OutcomeKind.MERGED_REVERTED, OutcomeKind.HELD_FIXED}:
        return Decision.HOLD
    if outcome in {OutcomeKind.HELD_OVERRIDDEN, OutcomeKind.MERGED_GOOD}:
        return Decision.MERGE
    return None


def _percentile_ms(values: Sequence[int], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    return round(float(ordered[min(len(ordered) - 1, rank - 1)]), 2)


def run_replay(
    records: Sequence[FeedbackRecord | ReplayBufferEntry | CheckRequest],
    config: OliveOilConfig,
    *,
    adapter_name: str = "replay-buffer",
    source_label: str = "",
    handler: CheckHandler | None = None,
    http_client: httpx.Client | None = None,
    shadow_log_override: Path | None = None,
) -> ReplaySummary:
    """Replay historical requests through ``CheckHandler`` without mutating caller state.

    Automatically engages Ticket #10's shadow execution in deterministic ``replay`` mode
    whenever ``config.inference.shadow_model`` is configured.
    """
    active_handler = handler
    if active_handler is None:
        runner = (
            ShadowRunner(log_path=shadow_log_override)
            if config.inference.shadow_model.strip()
            else None
        )
        active_handler = CheckHandler(
            config,
            http_client=http_client,
            shadow_runner=runner,
            shadow_mode="replay",
            shadow_async=False,
        )

    items: list[ReplayItemResult] = []
    latencies: list[int] = []
    holds_by_reason: dict[str, int] = {}
    merge_count = 0
    hold_count = 0
    error_count = 0
    fallback_count = 0
    labeled_count = 0
    matched_label_count = 0
    false_merges = 0
    false_holds = 0

    for entry in records:
        if isinstance(entry, CheckRequest):
            req = entry
            outcome = OutcomeKind.UNLABELED
            hist_label: Decision | None = None
        elif isinstance(entry, ReplayBufferEntry):
            req = entry.request
            outcome = entry.outcome
            hist_label = entry.label
        else:
            req = entry.request
            outcome = entry.outcome
            hist_label = _historical_label_for_outcome(outcome)

        try:
            response = active_handler.check(req, shadow_mode="replay", shadow_async=False)
        except (JudgeError, ValidationError) as exc:
            error_count += 1
            items.append(
                ReplayItemResult(
                    source_id=req.source_id,
                    repo=req.repo,
                    historical_outcome=outcome,
                    historical_label=hist_label,
                    error=str(exc),
                )
            )
            continue

        latencies.append(response.latency_ms)
        if response.fallback_applied is not None:
            fallback_count += 1

        if response.decision == Decision.HOLD:
            hold_count += 1
            if response.reason is not None:
                holds_by_reason[response.reason.value] = (
                    holds_by_reason.get(response.reason.value, 0) + 1
                )
        else:
            merge_count += 1

        matched: bool | None = None
        if hist_label is not None:
            labeled_count += 1
            matched = response.decision == hist_label
            if matched:
                matched_label_count += 1
            elif hist_label == Decision.HOLD and response.decision == Decision.MERGE:
                false_merges += 1
            elif hist_label == Decision.MERGE and response.decision == Decision.HOLD:
                false_holds += 1

        items.append(
            ReplayItemResult(
                source_id=req.source_id,
                repo=req.repo,
                decision=response.decision,
                reason=response.reason,
                quote=response.quote,
                confidence=response.confidence,
                latency_ms=response.latency_ms,
                signals_count=len(response.signals),
                fallback_applied=response.fallback_applied,
                historical_outcome=outcome,
                historical_label=hist_label,
                matched_historical_label=matched,
                error=None,
            )
        )

    mean_latency = round(sum(latencies) / len(latencies), 2) if latencies else None
    p95_latency = _percentile_ms(latencies, 95.0)

    return ReplaySummary(
        schema_version=1,
        adapter=adapter_name,
        source=source_label,
        model=active_handler.config.inference.model,
        shadow_model=active_handler.config.inference.shadow_model.strip(),
        total_replayed=len(records),
        merge_count=merge_count,
        hold_count=hold_count,
        error_count=error_count,
        fallback_count=fallback_count,
        holds_by_reason=holds_by_reason,
        labeled_count=labeled_count,
        matched_label_count=matched_label_count,
        false_merges=false_merges,
        false_holds=false_holds,
        mean_latency_ms=mean_latency,
        p95_latency_ms=p95_latency,
        items=items,
    )


def format_replay_summary(summary: ReplaySummary, *, limit: int = 25) -> str:
    """Format a ``ReplaySummary`` as concise human-readable text."""
    lines = [
        "Olive Oil Historical Replay Summary",
        f"Adapter: {summary.adapter}",
        f"Source: {summary.source or '(default)'}",
        f"Model: {summary.model}",
    ]
    if summary.shadow_model:
        lines.append(f"Shadow model: {summary.shadow_model} (logged in replay mode)")

    lines.append(
        f"Replayed: {summary.total_replayed} "
        f"(merge={summary.merge_count}, hold={summary.hold_count}, "
        f"errors={summary.error_count}, fallbacks={summary.fallback_count})"
    )

    if summary.holds_by_reason:
        reason_str = ", ".join(
            f"{k}={v}" for k, v in sorted(summary.holds_by_reason.items())
        )
        lines.append(f"Holds by reason: {reason_str}")

    if summary.labeled_count > 0:
        acc = (summary.matched_label_count / summary.labeled_count) * 100.0
        lines.append(
            f"Historical label match: {acc:.1f}% "
            f"({summary.matched_label_count}/{summary.labeled_count}; "
            f"false_merges={summary.false_merges}, false_holds={summary.false_holds})"
        )

    if summary.mean_latency_ms is not None and summary.p95_latency_ms is not None:
        lines.append(
            f"Latency: mean={summary.mean_latency_ms:.1f} ms, p95={summary.p95_latency_ms:.1f} ms"
        )

    if summary.items:
        shown = summary.items[: max(0, limit)]
        lines.append("")
        lines.append(f"Verdicts ({len(shown)} of {len(summary.items)} shown):")
        for item in shown:
            if item.error is not None:
                verdict_desc = f"ERROR ({item.error})"
            elif item.decision == Decision.HOLD and item.reason is not None:
                verdict_desc = f"hold({item.reason.value})"
            elif item.decision is not None:
                verdict_desc = item.decision.value
            else:
                verdict_desc = "unknown"
            hist_desc = (
                f" [historical={item.historical_outcome.value}]"
                if item.historical_outcome != OutcomeKind.UNLABELED
                else ""
            )
            repo_desc = f" ({item.repo})" if item.repo else ""
            lines.append(f"  - {item.source_id}{repo_desc}: {verdict_desc}{hist_desc}")

    return "\n".join(lines) + "\n"

