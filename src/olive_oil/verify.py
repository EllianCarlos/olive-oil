"""Stage C deterministic verbatim quote verifier, targeted repair retry, and fallback."""

from __future__ import annotations

import re
import time
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from olive_oil.config import OliveOilConfig, VerifierConfig
from olive_oil.judge import (
    JudgeClient,
    JudgeError,
    MalformedHoldError,
    build_allowed_sections,
)
from olive_oil.schema import (
    CheckRequest,
    CheckResponse,
    Decision,
    HoldReason,
    Quote,
    QuoteSource,
    RawJudgeVerdict,
    Signal,
    TokenUsage,
)

__all__ = [
    "FALLBACK_INVALID_HOLD",
    "FALLBACK_UNUSABLE_MERGED",
    "MAX_INFERENCE_RETRIES",
    "VerificationOutcome",
    "VerificationTelemetry",
    "build_allowed_sections",
    "normalize_for_match",
    "verify_verdict",
    "verify_with_retry",
    "verify_with_retry_detailed",
]

FALLBACK_INVALID_HOLD = "invalid_hold_coerced_to_merge"
FALLBACK_UNUSABLE_MERGED = "unusable_after_retry_merged"
MAX_INFERENCE_RETRIES = 1

_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")

_OUTER_QUOTE_PAIRS: tuple[tuple[str, str], ...] = (
    ("```", "```"),
    ('"""', '"""'),
    ("'''", "'''"),
    ('"', '"'),
    ("'", "'"),
    ("`", "`"),
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
)

_CANONICAL_REASONS_CSV = ", ".join(r.value for r in HoldReason)
_ALLOWED_SOURCES_CSV = ", ".join(s.value for s in QuoteSource)


@dataclass(frozen=True, slots=True)
class VerificationOutcome:
    """Result of deterministically validating a single raw Stage B judge verdict."""

    valid: bool
    reason: HoldReason | None = None
    quote: Quote | None = None
    rescued_source: bool = False
    diagnostic: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationTelemetry:
    """Execution telemetry from Stage C quote verification and retry loop."""

    repair_retries_used: int = 0
    inference_retries_used: int = 0
    rescued_source: bool = False
    hold_attempted_on_first_pass: bool = False
    first_pass_quote_valid: bool = True


def _strip_matching_outer_quotes(text: str) -> str:
    """Strip surrounding whitespace and matching outer quote/backtick pairs."""
    result = text.strip()
    changed = True
    while changed:
        changed = False
        for open_q, close_q in _OUTER_QUOTE_PAIRS:
            if (
                len(result) >= len(open_q) + len(close_q)
                and result.startswith(open_q)
                and result.endswith(close_q)
            ):
                result = result[len(open_q) : len(result) - len(close_q)].strip()
                changed = True
                break
    return result


def _normalize_section(text: str) -> str:
    """Normalize a haystack section without stripping content quotes at section edges."""
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _HORIZONTAL_WS_RE.sub(" ", normalized)
    return normalized


def normalize_for_match(text: str) -> str:
    """Normalize text deterministically for verbatim quote substring verification.

    Applies Unicode NFC, converts CRLF/CR line endings to LF, strips matching
    outer quotes/backticks, and collapses runs of horizontal whitespace to a
    single ASCII space while preserving newlines.
    """
    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _strip_matching_outer_quotes(normalized)
    normalized = _HORIZONTAL_WS_RE.sub(" ", normalized)
    return normalized


def verify_verdict(
    verdict: RawJudgeVerdict,
    sections: Mapping[QuoteSource, str],
    config: VerifierConfig,
) -> VerificationOutcome:
    """Validate a raw Stage B verdict against canonical reasons and verbatim sections."""
    if verdict.decision == Decision.MERGE:
        return VerificationOutcome(valid=True)

    if verdict.reason is None or not isinstance(verdict.reason, HoldReason):
        return VerificationOutcome(
            valid=False,
            diagnostic=(
                "Validation failed: `reason` must be one of the 5 canonical hold reasons "
                f"({_CANONICAL_REASONS_CSV}). Provide a valid reason with a verbatim quote, "
                "or return `decision: merge`."
            ),
        )

    if verdict.quote_source is None or not isinstance(verdict.quote_source, QuoteSource):
        return VerificationOutcome(
            valid=False,
            diagnostic=(
                "Validation failed: `quote_source` is required for a hold verdict and must be "
                f"one of ({_ALLOWED_SOURCES_CSV}). Copy an exact contiguous substring from an "
                "allowed section, or return `decision: merge`."
            ),
        )

    if verdict.quote_text is None or not verdict.quote_text.strip():
        return VerificationOutcome(
            valid=False,
            diagnostic=(
                "Validation failed: `quote_text` is required for a hold verdict. "
                "Copy an exact contiguous substring from an allowed section, "
                "or return `decision: merge`."
            ),
        )

    cleaned_quote = _strip_matching_outer_quotes(verdict.quote_text)
    normalized_quote = normalize_for_match(verdict.quote_text)
    if len(normalized_quote) < config.min_quote_chars:
        return VerificationOutcome(
            valid=False,
            diagnostic=(
                f"Validation failed: `quote_text` must be at least {config.min_quote_chars} "
                "characters long after normalization. Copy a longer exact contiguous substring "
                "from an allowed section, or return `decision: merge`."
            ),
        )

    claimed_source = verdict.quote_source
    claimed_section = sections.get(claimed_source, "")
    if claimed_section and normalized_quote in _normalize_section(claimed_section):
        return VerificationOutcome(
            valid=True,
            reason=verdict.reason,
            quote=Quote(source=claimed_source, text=cleaned_quote),
            rescued_source=False,
        )

    if config.allow_cross_source_rescue:
        matching_sources = [
            src
            for src, text in sections.items()
            if src != claimed_source and text and normalized_quote in _normalize_section(text)
        ]
        if len(matching_sources) == 1:
            return VerificationOutcome(
                valid=True,
                reason=verdict.reason,
                quote=Quote(source=matching_sources[0], text=cleaned_quote),
                rescued_source=True,
            )
        if len(matching_sources) > 1:
            matched_csv = ", ".join(s.value for s in matching_sources)
            return VerificationOutcome(
                valid=False,
                diagnostic=(
                    f"Validation failed: `quote_text` was not found verbatim in "
                    f"`{claimed_source.value}` and ambiguously matched multiple other sections "
                    f"({matched_csv}). Specify the exact `quote_source` and copy an exact "
                    "contiguous substring, or return `decision: merge`."
                ),
            )

    return VerificationOutcome(
        valid=False,
        diagnostic=(
            f"Validation failed: `quote_text` was not found verbatim in "
            f"`{claimed_source.value}`. Copy an exact contiguous substring from an allowed "
            "section, or return `decision: merge`."
        ),
    )


def verify_with_retry_detailed(
    request: CheckRequest,
    signals: Sequence[Signal],
    client: JudgeClient,
    config: OliveOilConfig,
    messages: Sequence[dict[str, str]],
    *,
    allowed_sections: Mapping[QuoteSource, str] | None = None,
) -> tuple[CheckResponse, VerificationTelemetry]:
    """Execute Stage B judging with Stage C verification, returning response and telemetry."""
    sections = (
        allowed_sections if allowed_sections is not None else build_allowed_sections(request)
    )
    conversation: list[dict[str, str]] = [dict(msg) for msg in messages]
    verifier_cfg = config.verifier
    signal_list = list(signals)

    repair_retries_used = 0
    inference_retries_used = 0
    total_input_tokens = 0
    total_output_tokens = 0
    sum_latency_ms = 0
    last_model = config.inference.model
    first_pass_recorded = False
    hold_attempted_on_first_pass = False
    first_pass_quote_valid = True
    rescued_source = False
    start = time.perf_counter()

    def _elapsed_latency() -> int:
        wall_ms = max(0, int((time.perf_counter() - start) * 1000))
        return max(sum_latency_ms, wall_ms)

    def _telemetry() -> VerificationTelemetry:
        return VerificationTelemetry(
            repair_retries_used=repair_retries_used,
            inference_retries_used=inference_retries_used,
            rescued_source=rescued_source,
            hold_attempted_on_first_pass=hold_attempted_on_first_pass,
            first_pass_quote_valid=first_pass_quote_valid,
        )

    def _fallback_merge(fallback_reason: str) -> tuple[CheckResponse, VerificationTelemetry]:
        response = CheckResponse(
            schema_version=1,
            decision=Decision.MERGE,
            reason=None,
            quote=None,
            confidence=0.0,
            model=last_model,
            signals=signal_list,
            latency_ms=_elapsed_latency(),
            tokens=TokenUsage(input=total_input_tokens, output=total_output_tokens),
            cost_microusd=0,
            fallback_applied=fallback_reason,
        )
        return response, _telemetry()

    while True:
        try:
            result = client.judge(conversation)
        except MalformedHoldError as exc:
            total_input_tokens += exc.tokens.input
            total_output_tokens += exc.tokens.output
            sum_latency_ms += exc.latency_ms
            last_model = exc.model
            if not first_pass_recorded:
                first_pass_recorded = True
                hold_attempted_on_first_pass = True
                first_pass_quote_valid = False
            if repair_retries_used < verifier_cfg.max_repair_retries:
                repair_retries_used += 1
                conversation.append({"role": "assistant", "content": exc.raw_content})
                conversation.append({"role": "user", "content": exc.diagnostic})
                continue
            return _fallback_merge(FALLBACK_INVALID_HOLD)
        except JudgeError as exc:
            if inference_retries_used < MAX_INFERENCE_RETRIES:
                inference_retries_used += 1
                continue
            if verifier_cfg.fail_open_on_unusable:
                return _fallback_merge(FALLBACK_UNUSABLE_MERGED)
            raise JudgeError(str(exc), error_code="unusable_after_retry") from exc

        total_input_tokens += result.tokens.input
        total_output_tokens += result.tokens.output
        sum_latency_ms += result.latency_ms
        last_model = result.model

        outcome = verify_verdict(result.verdict, sections, verifier_cfg)
        if not first_pass_recorded:
            first_pass_recorded = True
            if result.verdict.decision == Decision.HOLD:
                hold_attempted_on_first_pass = True
                first_pass_quote_valid = outcome.valid
            else:
                hold_attempted_on_first_pass = False
                first_pass_quote_valid = True

        if outcome.valid:
            rescued_source = outcome.rescued_source
            response = CheckResponse(
                schema_version=1,
                decision=result.verdict.decision,
                reason=outcome.reason,
                quote=outcome.quote,
                confidence=result.verdict.confidence,
                model=result.model,
                signals=signal_list,
                latency_ms=_elapsed_latency(),
                tokens=TokenUsage(input=total_input_tokens, output=total_output_tokens),
                cost_microusd=0,
                fallback_applied=None,
            )
            return response, _telemetry()

        if repair_retries_used < verifier_cfg.max_repair_retries:
            repair_retries_used += 1
            conversation.append({"role": "assistant", "content": result.raw_content})
            conversation.append(
                {
                    "role": "user",
                    "content": outcome.diagnostic or "Validation failed.",
                }
            )
            continue

        return _fallback_merge(FALLBACK_INVALID_HOLD)


def verify_with_retry(
    request: CheckRequest,
    signals: Sequence[Signal],
    client: JudgeClient,
    config: OliveOilConfig,
    messages: Sequence[dict[str, str]],
    *,
    allowed_sections: Mapping[QuoteSource, str] | None = None,
) -> CheckResponse:
    """Execute Stage B judging with Stage C verification, targeted repair retry, and fallbacks.

    ``allowed_sections`` can be supplied directly (e.g. by Ticket #4's token-budget
    normalizer) so verbatim quote checks align with the exact section text sent to
    the judge. When omitted, sections are built via ``build_allowed_sections(request)``.
    """
    response, _telemetry = verify_with_retry_detailed(
        request,
        signals,
        client,
        config,
        messages,
        allowed_sections=allowed_sections,
    )
    return response
