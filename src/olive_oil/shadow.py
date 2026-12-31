"""Shadow mode execution, redacted disagreement logging, and report summaries."""

from __future__ import annotations

import logging
import math
import statistics
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from olive_oil.config import OliveOilConfig
from olive_oil.normalize import redact_payload
from olive_oil.schema import (
    CheckRequest,
    CheckResponse,
    Decision,
    HoldReason,
    Quote,
    QuoteSource,
    Signal,
    TokenUsage,
)
from olive_oil.verify import FALLBACK_INVALID_HOLD, verify_with_retry

if TYPE_CHECKING:
    from olive_oil.judge import CheckHandler, VerdictVerifier

__all__ = [
    "DisagreementCase",
    "DisagreementKind",
    "LatencySummary",
    "RedactedRequestSummary",
    "ShadowErrorCase",
    "ShadowLogRecord",
    "ShadowMode",
    "ShadowReport",
    "ShadowRunner",
    "ShadowVerdictSummary",
    "format_shadow_report",
    "load_shadow_records",
    "replay_with_shadow",
    "shadow_log_path",
    "summarize_shadow_records",
]

logger = logging.getLogger(__name__)

ShadowMode = Literal["live", "replay"]
DisagreementKind = Literal[
    "none",
    "active_merge_shadow_hold",
    "active_hold_shadow_merge",
    "reason_mismatch",
    "shadow_error",
]

_LOG_WRITE_LOCK = threading.Lock()
_DEFAULT_MAX_CONCURRENT_SHADOW = 4
_REQUEST_SUMMARY_MAX_CHARS = 500


class ShadowVerdictSummary(BaseModel):
    """Side-by-side verdict telemetry for either the active or shadow model."""

    model_config = ConfigDict(extra="forbid")

    model: str
    decision: Decision | None = None
    reason: HoldReason | None = None
    quote: Quote | None = None
    quote_valid: bool | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_ms: int = Field(default=0, ge=0)
    tokens: TokenUsage | None = None
    fallback_applied: str | None = None
    error: str | None = None


class RedactedRequestSummary(BaseModel):
    """Concise redacted request metadata persisted alongside shadow verdicts."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    caller: str
    repo: str
    request: str
    diff_files: list[str] = Field(default_factory=list)
    sensitive_files: list[str] = Field(default_factory=list)
    signals: list[Signal] = Field(default_factory=list)


class ShadowLogRecord(BaseModel):
    """Single JSONL record appended to ``<data_dir>/logs/shadow.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    timestamp: str
    mode: ShadowMode = "live"
    source_id: str
    caller: str
    repo: str
    request_summary: RedactedRequestSummary
    active: ShadowVerdictSummary
    shadow: ShadowVerdictSummary
    agreement: bool | None = None
    reason_agreement: bool | None = None
    disagreement_kind: DisagreementKind = "none"
    latency_delta_ms: int | None = None


def shadow_log_path(config: OliveOilConfig) -> Path:
    """Return the canonical shadow JSONL log path under ``storage.data_dir``."""
    return Path(config.storage.data_dir) / "logs" / "shadow.jsonl"


def _quote_validity_from_response(response: CheckResponse) -> bool | None:
    if response.fallback_applied == FALLBACK_INVALID_HOLD:
        return False
    if response.decision == Decision.HOLD and response.fallback_applied is None:
        return True
    return None


def _verdict_summary_from_response(response: CheckResponse) -> ShadowVerdictSummary:
    return ShadowVerdictSummary(
        model=response.model,
        decision=response.decision,
        reason=response.reason,
        quote=response.quote,
        quote_valid=_quote_validity_from_response(response),
        confidence=response.confidence,
        latency_ms=response.latency_ms,
        tokens=response.tokens,
        fallback_applied=response.fallback_applied,
        error=None,
    )


def _classify_comparison(
    active: ShadowVerdictSummary,
    shadow: ShadowVerdictSummary,
) -> tuple[bool | None, bool | None, DisagreementKind]:
    if shadow.error is not None or shadow.decision is None or active.decision is None:
        return None, None, "shadow_error"

    if active.decision == shadow.decision:
        if active.decision == Decision.HOLD:
            if active.reason == shadow.reason:
                return True, True, "none"
            return True, False, "reason_mismatch"
        return True, None, "none"

    if active.decision == Decision.MERGE and shadow.decision == Decision.HOLD:
        return False, False, "active_merge_shadow_hold"
    return False, False, "active_hold_shadow_merge"


def _build_request_summary(
    request: CheckRequest,
    signals: Sequence[Signal],
) -> RedactedRequestSummary:
    req_text = request.request.strip()
    if len(req_text) > _REQUEST_SUMMARY_MAX_CHARS:
        req_text = req_text[: _REQUEST_SUMMARY_MAX_CHARS - 3].rstrip() + "..."
    return RedactedRequestSummary(
        source_id=request.source_id,
        caller=request.caller,
        repo=request.repo,
        request=req_text,
        diff_files=[f.path for f in request.diff.files],
        sensitive_files=list(request.diff.sensitive_files),
        signals=list(signals),
    )


def _build_shadow_config(effective_config: OliveOilConfig) -> OliveOilConfig:
    shadow_cfg = effective_config.model_copy(deep=True)
    shadow_cfg.inference.model = effective_config.inference.shadow_model.strip()
    shadow_cfg.inference.shadow_model = ""
    # Do not mask shadow backend failures as silent merges; log them as shadow_error instead.
    shadow_cfg.verifier.fail_open_on_unusable = False
    return shadow_cfg


def _append_shadow_record(path: Path, record: ShadowLogRecord) -> None:
    line = record.model_dump_json() + "\n"
    with _LOG_WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()


class ShadowRunner:
    """Executes configured shadow candidate models and logs redacted side-by-side records."""

    def __init__(
        self,
        *,
        log_path: Path | None = None,
        max_concurrent: int = _DEFAULT_MAX_CONCURRENT_SHADOW,
    ) -> None:
        self._log_path = log_path
        self._semaphore = threading.Semaphore(max(1, max_concurrent))
        self._lock = threading.Lock()
        self._pending: set[Future[ShadowLogRecord | None]] = set()

    def dispatch(
        self,
        *,
        request: CheckRequest,
        active_response: CheckResponse,
        signals: Sequence[Signal],
        messages: Sequence[dict[str, str]],
        allowed_sections: Mapping[QuoteSource, str] | None,
        effective_config: OliveOilConfig,
        mode: ShadowMode = "live",
        async_execution: bool = True,
        http_client: httpx.Client | None = None,
        verdict_verifier: VerdictVerifier | None = None,
    ) -> Future[ShadowLogRecord | None] | None:
        """Run shadow execution synchronously or in a non-blocking background thread."""
        if not effective_config.inference.shadow_model.strip():
            return None

        frozen_signals = list(signals)
        frozen_messages = [dict(m) for m in messages]
        frozen_sections = dict(allowed_sections) if allowed_sections is not None else None

        if not async_execution:
            future: Future[ShadowLogRecord | None] = Future()
            record = self.run_sync(
                request=request,
                active_response=active_response,
                signals=frozen_signals,
                messages=frozen_messages,
                allowed_sections=frozen_sections,
                effective_config=effective_config,
                mode=mode,
                http_client=http_client,
                verdict_verifier=verdict_verifier,
            )
            future.set_result(record)
            return future

        bg_future: Future[ShadowLogRecord | None] = Future()
        with self._lock:
            self._pending.add(bg_future)

        def _worker() -> None:
            record: ShadowLogRecord | None = None
            try:
                with self._semaphore:
                    record = self.run_sync(
                        request=request,
                        active_response=active_response,
                        signals=frozen_signals,
                        messages=frozen_messages,
                        allowed_sections=frozen_sections,
                        effective_config=effective_config,
                        mode=mode,
                        http_client=http_client,
                        verdict_verifier=verdict_verifier,
                    )
            except Exception:  # pragma: no cover - run_sync already swallows errors
                logger.warning("Unexpected shadow execution failure", exc_info=True)
            finally:
                if not bg_future.done():
                    bg_future.set_result(record)
                with self._lock:
                    self._pending.discard(bg_future)

        thread = threading.Thread(
            target=_worker,
            name=f"olive-oil-shadow-{request.source_id}",
            daemon=True,
        )
        thread.start()
        return bg_future

    def run_sync(
        self,
        *,
        request: CheckRequest,
        active_response: CheckResponse,
        signals: Sequence[Signal],
        messages: Sequence[dict[str, str]],
        allowed_sections: Mapping[QuoteSource, str] | None,
        effective_config: OliveOilConfig,
        mode: ShadowMode = "live",
        http_client: httpx.Client | None = None,
        verdict_verifier: VerdictVerifier | None = None,
    ) -> ShadowLogRecord | None:
        """Run the shadow candidate safely, redact secrets, and append to ``shadow.jsonl``."""
        shadow_model_name = effective_config.inference.shadow_model.strip()
        if not shadow_model_name:
            return None

        from olive_oil.judge import JudgeClient

        shadow_cfg = _build_shadow_config(effective_config)
        shadow_client = JudgeClient(shadow_cfg.inference, http_client=http_client)
        start = time.perf_counter()

        try:
            if verdict_verifier is not None:
                shadow_resp = verdict_verifier(
                    request, signals, shadow_client, shadow_cfg, messages
                )
            else:
                shadow_resp = verify_with_retry(
                    request,
                    signals,
                    shadow_client,
                    shadow_cfg,
                    messages,
                    allowed_sections=allowed_sections,
                )
            shadow_summary = _verdict_summary_from_response(shadow_resp)
        except Exception as exc:
            elapsed_ms = max(0, int((time.perf_counter() - start) * 1000))
            shadow_summary = ShadowVerdictSummary(
                model=shadow_model_name,
                decision=None,
                reason=None,
                quote=None,
                quote_valid=None,
                confidence=None,
                latency_ms=elapsed_ms,
                tokens=None,
                fallback_applied=None,
                error=str(exc),
            )

        active_summary = _verdict_summary_from_response(active_response)
        agreement, reason_agreement, disagreement_kind = _classify_comparison(
            active_summary, shadow_summary
        )
        latency_delta_ms: int | None = (
            shadow_summary.latency_ms - active_summary.latency_ms
            if shadow_summary.error is None
            else None
        )

        raw_record = ShadowLogRecord(
            schema_version=1,
            timestamp=datetime.now(UTC).isoformat(),
            mode=mode,
            source_id=request.source_id,
            caller=request.caller,
            repo=request.repo,
            request_summary=_build_request_summary(request, signals),
            active=active_summary,
            shadow=shadow_summary,
            agreement=agreement,
            reason_agreement=reason_agreement,
            disagreement_kind=disagreement_kind,
            latency_delta_ms=latency_delta_ms,
        )

        redacted_dict: dict[str, Any] = redact_payload(
            raw_record.model_dump(mode="python"),
            effective_config,
            repo=request.repo or None,
        )
        redacted_record = ShadowLogRecord.model_validate(redacted_dict)

        target_path = self._log_path or shadow_log_path(effective_config)
        try:
            _append_shadow_record(target_path, redacted_record)
        except OSError:
            logger.warning("Failed to append shadow log entry to %s", target_path, exc_info=True)

        return redacted_record

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for all currently in-flight background shadow tasks to finish."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                snapshot = list(self._pending)
            if not snapshot:
                return True
            for fut in snapshot:
                remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
                try:
                    fut.result(timeout=remaining)
                except TimeoutError:
                    return False
                except Exception:
                    continue
            if deadline is not None and time.monotonic() >= deadline:
                with self._lock:
                    return not self._pending


def replay_with_shadow(
    requests: Iterable[CheckRequest],
    config: OliveOilConfig,
    *,
    handler: CheckHandler | None = None,
    log_path: Path | None = None,
    http_client: httpx.Client | None = None,
) -> list[CheckResponse]:
    """Replay historical merge-check requests with deterministic ``replay`` shadow logging."""
    if handler is None:
        from olive_oil.judge import CheckHandler

        runner = ShadowRunner(log_path=log_path)
        active_handler = CheckHandler(
            config,
            http_client=http_client,
            shadow_runner=runner,
            shadow_mode="replay",
            shadow_async=False,
        )
    else:
        active_handler = handler

    responses: list[CheckResponse] = []
    for request in requests:
        responses.append(
            active_handler.check(request, shadow_mode="replay", shadow_async=False)
        )
    return responses


class LatencySummary(BaseModel):
    """Aggregate active vs. shadow latency statistics (in milliseconds)."""

    model_config = ConfigDict(extra="forbid")

    active_mean_ms: float | None = None
    shadow_mean_ms: float | None = None
    active_p95_ms: float | None = None
    shadow_p95_ms: float | None = None
    mean_delta_ms: float | None = None
    median_delta_ms: float | None = None
    p95_delta_ms: float | None = None


class DisagreementCase(BaseModel):
    """Concise side-by-side summary of a single active vs. shadow disagreement."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    repo: str
    mode: ShadowMode
    disagreement_kind: DisagreementKind
    active_model: str
    shadow_model: str
    active_decision: Decision
    active_reason: HoldReason | None = None
    active_quote: str | None = None
    shadow_decision: Decision
    shadow_reason: HoldReason | None = None
    shadow_quote: str | None = None
    shadow_quote_valid: bool | None = None
    latency_delta_ms: int | None = None
    request_excerpt: str = ""


class ShadowErrorCase(BaseModel):
    """Summary of a recorded shadow execution failure."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    repo: str
    mode: ShadowMode
    shadow_model: str
    error: str


class ShadowReport(BaseModel):
    """Owner-facing summary of shadow execution agreement, disagreements, and latency."""

    model_config = ConfigDict(extra="forbid")

    log_path: str
    total_records: int = 0
    compared_records: int = 0
    shadow_errors: int = 0
    active_models: list[str] = Field(default_factory=list)
    shadow_models: list[str] = Field(default_factory=list)
    agreements: int = 0
    disagreements: int = 0
    agreement_rate: float | None = None
    active_merge_shadow_hold: int = 0
    active_hold_shadow_merge: int = 0
    both_merge: int = 0
    both_hold: int = 0
    both_hold_reason_match: int = 0
    both_hold_reason_mismatch: int = 0
    active_quote_valid_count: int = 0
    active_quote_invalid_count: int = 0
    shadow_quote_valid_count: int = 0
    shadow_quote_invalid_count: int = 0
    latency: LatencySummary = Field(default_factory=LatencySummary)
    disagreement_cases: list[DisagreementCase] = Field(default_factory=list)
    error_cases: list[ShadowErrorCase] = Field(default_factory=list)


def _percentile(values: Sequence[int | float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    idx = min(len(ordered) - 1, rank - 1)
    return round(ordered[idx], 2)


def _mean(values: Sequence[int | float]) -> float | None:
    if not values:
        return None
    return round(sum(float(v) for v in values) / len(values), 2)


def load_shadow_records(
    log_path: Path,
    *,
    shadow_model: str | None = None,
) -> list[ShadowLogRecord]:
    """Load validated shadow log records from ``shadow.jsonl`` (empty list if missing)."""
    if not log_path.is_file():
        return []

    records: list[ShadowLogRecord] = []
    with log_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                record = ShadowLogRecord.model_validate_json(stripped)
            except ValidationError as exc:
                raise ValueError(
                    f"Malformed shadow log entry at {log_path}:{line_no}: {exc}"
                ) from exc
            if shadow_model and record.shadow.model != shadow_model:
                continue
            records.append(record)
    return records


def summarize_shadow_records(
    records: Sequence[ShadowLogRecord],
    *,
    log_path: Path | str = "",
) -> ShadowReport:
    """Compute agreement, disagreement breakdowns, quote validity, and latency deltas."""
    active_models: list[str] = []
    shadow_models: list[str] = []
    active_latencies: list[int] = []
    shadow_latencies: list[int] = []
    latency_deltas: list[int] = []

    compared = 0
    shadow_errors = 0
    agreements = 0
    disagreements = 0
    active_merge_shadow_hold = 0
    active_hold_shadow_merge = 0
    both_merge = 0
    both_hold = 0
    both_hold_reason_match = 0
    both_hold_reason_mismatch = 0
    active_quote_valid = 0
    active_quote_invalid = 0
    shadow_quote_valid = 0
    shadow_quote_invalid = 0
    disagreement_cases: list[DisagreementCase] = []
    error_cases: list[ShadowErrorCase] = []

    for rec in records:
        if rec.active.model not in active_models:
            active_models.append(rec.active.model)
        if rec.shadow.model not in shadow_models:
            shadow_models.append(rec.shadow.model)

        if rec.active.quote_valid is True:
            active_quote_valid += 1
        elif rec.active.quote_valid is False:
            active_quote_invalid += 1

        if rec.shadow.quote_valid is True:
            shadow_quote_valid += 1
        elif rec.shadow.quote_valid is False:
            shadow_quote_invalid += 1

        if (
            rec.disagreement_kind == "shadow_error"
            or rec.shadow.error is not None
            or rec.shadow.decision is None
            or rec.active.decision is None
        ):
            shadow_errors += 1
            error_cases.append(
                ShadowErrorCase(
                    source_id=rec.source_id,
                    repo=rec.repo,
                    mode=rec.mode,
                    shadow_model=rec.shadow.model,
                    error=rec.shadow.error or "unknown shadow error",
                )
            )
            continue

        compared += 1
        active_latencies.append(rec.active.latency_ms)
        shadow_latencies.append(rec.shadow.latency_ms)
        delta = (
            rec.latency_delta_ms
            if rec.latency_delta_ms is not None
            else rec.shadow.latency_ms - rec.active.latency_ms
        )
        latency_deltas.append(delta)

        if rec.active.decision == rec.shadow.decision:
            agreements += 1
            if rec.active.decision == Decision.MERGE:
                both_merge += 1
            else:
                both_hold += 1
                if rec.active.reason == rec.shadow.reason:
                    both_hold_reason_match += 1
                else:
                    both_hold_reason_mismatch += 1
                    disagreement_cases.append(
                        DisagreementCase(
                            source_id=rec.source_id,
                            repo=rec.repo,
                            mode=rec.mode,
                            disagreement_kind="reason_mismatch",
                            active_model=rec.active.model,
                            shadow_model=rec.shadow.model,
                            active_decision=rec.active.decision,
                            active_reason=rec.active.reason,
                            active_quote=rec.active.quote.text if rec.active.quote else None,
                            shadow_decision=rec.shadow.decision,
                            shadow_reason=rec.shadow.reason,
                            shadow_quote=rec.shadow.quote.text if rec.shadow.quote else None,
                            shadow_quote_valid=rec.shadow.quote_valid,
                            latency_delta_ms=delta,
                            request_excerpt=rec.request_summary.request[:160],
                        )
                    )
        else:
            disagreements += 1
            if rec.active.decision == Decision.MERGE and rec.shadow.decision == Decision.HOLD:
                active_merge_shadow_hold += 1
                kind: DisagreementKind = "active_merge_shadow_hold"
            else:
                active_hold_shadow_merge += 1
                kind = "active_hold_shadow_merge"
            disagreement_cases.append(
                DisagreementCase(
                    source_id=rec.source_id,
                    repo=rec.repo,
                    mode=rec.mode,
                    disagreement_kind=kind,
                    active_model=rec.active.model,
                    shadow_model=rec.shadow.model,
                    active_decision=rec.active.decision,
                    active_reason=rec.active.reason,
                    active_quote=rec.active.quote.text if rec.active.quote else None,
                    shadow_decision=rec.shadow.decision,
                    shadow_reason=rec.shadow.reason,
                    shadow_quote=rec.shadow.quote.text if rec.shadow.quote else None,
                    shadow_quote_valid=rec.shadow.quote_valid,
                    latency_delta_ms=delta,
                    request_excerpt=rec.request_summary.request[:160],
                )
            )

    agreement_rate = round(agreements / compared, 4) if compared > 0 else None
    latency = LatencySummary(
        active_mean_ms=_mean(active_latencies),
        shadow_mean_ms=_mean(shadow_latencies),
        active_p95_ms=_percentile(active_latencies, 95.0),
        shadow_p95_ms=_percentile(shadow_latencies, 95.0),
        mean_delta_ms=_mean(latency_deltas),
        median_delta_ms=(
            round(float(statistics.median(latency_deltas)), 2) if latency_deltas else None
        ),
        p95_delta_ms=_percentile(latency_deltas, 95.0),
    )

    return ShadowReport(
        log_path=str(log_path),
        total_records=len(records),
        compared_records=compared,
        shadow_errors=shadow_errors,
        active_models=active_models,
        shadow_models=shadow_models,
        agreements=agreements,
        disagreements=disagreements,
        agreement_rate=agreement_rate,
        active_merge_shadow_hold=active_merge_shadow_hold,
        active_hold_shadow_merge=active_hold_shadow_merge,
        both_merge=both_merge,
        both_hold=both_hold,
        both_hold_reason_match=both_hold_reason_match,
        both_hold_reason_mismatch=both_hold_reason_mismatch,
        active_quote_valid_count=active_quote_valid,
        active_quote_invalid_count=active_quote_invalid,
        shadow_quote_valid_count=shadow_quote_valid,
        shadow_quote_invalid_count=shadow_quote_invalid,
        latency=latency,
        disagreement_cases=disagreement_cases,
        error_cases=error_cases,
    )


def _fmt_ms(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "n/a"
    if signed:
        return f"{value:+.1f} ms"
    return f"{value:.1f} ms"


def format_shadow_report(report: ShadowReport, *, limit: int = 20) -> str:
    """Format a ShadowReport as a concise human-readable summary for manual promotion review."""
    lines: list[str] = [
        "Olive Oil Shadow Mode Report",
        f"Log file: {report.log_path or '(in-memory)'}",
        f"Records: {report.total_records} total "
        f"({report.compared_records} compared, {report.shadow_errors} shadow errors)",
    ]

    if report.active_models:
        lines.append(f"Active model(s): {', '.join(report.active_models)}")
    if report.shadow_models:
        lines.append(f"Shadow model(s): {', '.join(report.shadow_models)}")

    if report.total_records == 0:
        lines.append("")
        lines.append("No shadow records found. Configure inference.shadow_model to collect data.")
        return "\n".join(lines) + "\n"

    if report.agreement_rate is not None:
        pct = report.agreement_rate * 100.0
        lines.append(
            f"Agreement rate: {pct:.1f}% ({report.agreements}/{report.compared_records})"
        )
    else:
        lines.append("Agreement rate: n/a (0 compared records)")

    lines.extend(
        [
            "",
            "Decision breakdown:",
            f"  Both merge: {report.both_merge}",
            f"  Both hold: {report.both_hold} "
            f"(reason match: {report.both_hold_reason_match}, "
            f"reason mismatch: {report.both_hold_reason_mismatch})",
            f"  Active merge vs shadow hold: {report.active_merge_shadow_hold}",
            f"  Active hold vs shadow merge: {report.active_hold_shadow_merge}",
            "",
            "Quote validity (hold attempts):",
            f"  Active: {report.active_quote_valid_count} valid, "
            f"{report.active_quote_invalid_count} coerced/invalid",
            f"  Shadow: {report.shadow_quote_valid_count} valid, "
            f"{report.shadow_quote_invalid_count} coerced/invalid",
            "",
            "Latency (compared records):",
            f"  Active mean / p95: {_fmt_ms(report.latency.active_mean_ms)} / "
            f"{_fmt_ms(report.latency.active_p95_ms)}",
            f"  Shadow mean / p95: {_fmt_ms(report.latency.shadow_mean_ms)} / "
            f"{_fmt_ms(report.latency.shadow_p95_ms)}",
            f"  Delta (shadow - active) mean / median / p95: "
            f"{_fmt_ms(report.latency.mean_delta_ms, signed=True)} / "
            f"{_fmt_ms(report.latency.median_delta_ms, signed=True)} / "
            f"{_fmt_ms(report.latency.p95_delta_ms, signed=True)}",
        ]
    )

    if report.disagreement_cases:
        shown = report.disagreement_cases[: max(0, limit)]
        lines.append("")
        lines.append(
            f"Disagreement cases ({len(shown)} of {len(report.disagreement_cases)} shown):"
        )
        for case in shown:
            active_desc = (
                f"{case.active_decision.value}({case.active_reason.value})"
                if case.active_reason
                else case.active_decision.value
            )
            shadow_desc = (
                f"{case.shadow_decision.value}({case.shadow_reason.value})"
                if case.shadow_reason
                else case.shadow_decision.value
            )
            delta_str = (
                f"{case.latency_delta_ms:+d} ms"
                if case.latency_delta_ms is not None
                else "n/a"
            )
            lines.append(
                f"  - [{case.disagreement_kind}] {case.source_id} ({case.repo}, {case.mode}): "
                f"active={active_desc} vs shadow={shadow_desc} (delta {delta_str})"
            )
            if case.shadow_quote:
                lines.append(f"      shadow quote: {case.shadow_quote!r}")
            elif case.active_quote:
                lines.append(f"      active quote: {case.active_quote!r}")

    if report.error_cases:
        shown_err = report.error_cases[: max(0, limit)]
        lines.append("")
        lines.append(f"Shadow errors ({len(shown_err)} of {len(report.error_cases)} shown):")
        for err in shown_err:
            lines.append(
                f"  - {err.source_id} ({err.repo}, {err.shadow_model}): {err.error}"
            )

    lines.append("")
    lines.append(
        "Promotion is manual: inspect disagreements above before updating "
        "inference.model in olive-oil.toml."
    )
    return "\n".join(lines) + "\n"
