"""Service-agnostic v1 merge-check request, response, and judge output schemas."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Decision(StrEnum):
    """Final semantic merge-check decision."""

    MERGE = "merge"
    HOLD = "hold"


class HoldReason(StrEnum):
    """Five canonical reasons allowed for a hold verdict."""

    OFF_REQUEST = "off_request"
    REVIEWER_ADVISED_AGAINST = "reviewer_advised_against"
    DESTRUCTIVE_OR_IRREVERSIBLE = "destructive_or_irreversible"
    SECRET_EXPOSURE = "secret_exposure"
    UNREQUESTED_SENSITIVE_FILES = "unrequested_sensitive_files"


class QuoteSource(StrEnum):
    """Allowed input sections from which a verbatim hold quote may be drawn."""

    REQUEST = "request"
    DIFF = "diff"
    REVIEW = "review"
    VERIFY = "verify"
    CHOICES = "choices"


class Step1Checks(BaseModel):
    """Optional summary of deterministic Step 1 checks supplied by the caller."""

    model_config = ConfigDict(extra="forbid")

    all_passed: bool = True
    ci_status: str = "passed"
    reviewed_commit_pinned: bool = True
    notes: list[str] = Field(default_factory=list)


class DiffFile(BaseModel):
    """File-level diff metadata for a single changed path."""

    model_config = ConfigDict(extra="forbid")

    path: str
    status: str
    old_path: str | None = None
    additions: int = Field(default=0, ge=0)
    deletions: int = Field(default=0, ge=0)


class DiffPayload(BaseModel):
    """Diff facts and patch summary included in a merge-check request."""

    model_config = ConfigDict(extra="forbid")

    files: list[DiffFile] = Field(default_factory=list)
    sensitive_files: list[str] = Field(default_factory=list)
    patch_summary: str = ""


class ReviewFinding(BaseModel):
    """Single structured code-review finding."""

    model_config = ConfigDict(extra="forbid")

    severity: str = "non-blocking"
    text: str
    evidence: str = ""


class ReviewPayload(BaseModel):
    """Code review verdict, findings, and notes."""

    model_config = ConfigDict(extra="forbid")

    verdict: str = "approve"
    does_what_was_asked: bool | None = None
    code_quality: str | None = None
    findings: list[ReviewFinding] = Field(default_factory=list)
    notes: str = ""


class VerifyPayload(BaseModel):
    """Verification command execution summary."""

    model_config = ConfigDict(extra="forbid")

    command: str = ""
    exit_code: int = 0
    output_tail: str = ""


class ChoiceItem(BaseModel):
    """Structured implementation choice or feedback item (never free-form handoff prose)."""

    model_config = ConfigDict(extra="forbid")

    topic: str
    chosen: str
    alternatives: list[str] = Field(default_factory=list)
    reason: str = ""


class CheckRequest(BaseModel):
    """Service-agnostic v1 merge-check request contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    source_id: str
    caller: str = "generic"
    repo: str = ""
    request: str
    step1_checks: Step1Checks | None = None
    diff: DiffPayload
    review: ReviewPayload = Field(default_factory=ReviewPayload)
    verify: VerifyPayload | None = None
    choices: list[ChoiceItem] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _reject_author_handoff(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for key in data:
                if isinstance(key, str) and "handoff" in key.lower():
                    raise ValueError(
                        f"Author handoff field '{key}' is not permitted in merge-check requests"
                    )
        return data


class Quote(BaseModel):
    """Verbatim quote supporting a hold verdict."""

    model_config = ConfigDict(extra="forbid")

    source: QuoteSource
    text: str


class Signal(BaseModel):
    """Advisory pre-signal surfaced by Stage A detectors."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    source: str
    match: str


class TokenUsage(BaseModel):
    """Input and output token counts reported by the inference backend."""

    model_config = ConfigDict(extra="forbid")

    input: int = Field(default=0, ge=0)
    output: int = Field(default=0, ge=0)


class AuxiliaryRiskSummary(BaseModel):
    """Advisory confidence-calibration and audit-flag metadata from an auxiliary scorer."""

    model_config = ConfigDict(extra="forbid")

    scorer: str
    hold_probability: float = Field(ge=0.0, le=1.0)
    raw_judge_confidence: float = Field(ge=0.0, le=1.0)
    calibrated_confidence: float = Field(ge=0.0, le=1.0)
    borderline: bool = False
    audit_recommended: bool = False
    audit_reason: str | None = None


class CheckResponse(BaseModel):
    """Service-agnostic v1 merge-check response contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    decision: Decision
    reason: HoldReason | None = None
    quote: Quote | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    model: str
    signals: list[Signal] = Field(default_factory=list)
    latency_ms: int = Field(ge=0)
    tokens: TokenUsage
    cost_microusd: int = Field(default=0, ge=0)
    fallback_applied: str | None = None
    audit_flag: bool = False
    auxiliary_risk: AuxiliaryRiskSummary | None = None

    @model_validator(mode="after")
    def _validate_decision_invariants(self) -> CheckResponse:
        if self.decision == Decision.HOLD:
            if self.reason is None:
                raise ValueError("Hold verdicts must include a canonical reason")
            if self.quote is None or not self.quote.text.strip():
                raise ValueError("Hold verdicts must include a non-empty quote")
        else:
            if self.reason is not None:
                raise ValueError("Merge verdicts must not include a hold reason")
            if self.quote is not None:
                raise ValueError("Merge verdicts must not include a hold quote")
        return self


class RawJudgeVerdict(BaseModel):
    """Structured JSON verdict emitted directly by the Stage B SLM judge."""

    model_config = ConfigDict(extra="forbid")

    decision: Decision
    reason: HoldReason | None = None
    quote_source: QuoteSource | None = None
    quote_text: str | None = None
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class HealthResponse(BaseModel):
    """Response payload for GET /v1/health."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"] = "ok"
    schema_version: Literal[1] = 1
    backend: str
    model: str


def judge_output_json_schema() -> dict[str, Any]:
    """Return a JSON Schema dict for constrained decoding on Ollama and OpenAI-compatible APIs."""
    return {
        "type": "object",
        "properties": {
            "decision": {
                "type": "string",
                "enum": [d.value for d in Decision],
            },
            "reason": {
                "type": ["string", "null"],
                "enum": [*(r.value for r in HoldReason), None],
            },
            "quote_source": {
                "type": ["string", "null"],
                "enum": [*(s.value for s in QuoteSource), None],
            },
            "quote_text": {
                "type": ["string", "null"],
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
        },
        "required": [
            "decision",
            "reason",
            "quote_source",
            "quote_text",
            "confidence",
        ],
        "additionalProperties": False,
    }
