"""Base abstractions and normalized outcome models for feedback ingestion adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from olive_oil.schema import CheckRequest, HoldReason, Quote

__all__ = [
    "OUTCOME_PRECEDENCE",
    "FeedbackAdapter",
    "FeedbackRecord",
    "OutcomeKind",
    "normalize_outcome",
]


class OutcomeKind(StrEnum):
    """Canonical caller audit outcomes mapped by selective-label replay rules."""

    MERGED_REVERTED = "merged_reverted"
    HELD_OVERRIDDEN = "held_overridden"
    HELD_FIXED = "held_fixed"
    MERGED_GOOD = "merged_good"
    UNLABELED = "unlabeled"


OUTCOME_PRECEDENCE: dict[OutcomeKind, int] = {
    OutcomeKind.UNLABELED: 0,
    OutcomeKind.MERGED_GOOD: 1,
    OutcomeKind.HELD_FIXED: 2,
    OutcomeKind.HELD_OVERRIDDEN: 3,
    OutcomeKind.MERGED_REVERTED: 4,
}

_OUTCOME_ALIASES: dict[str, OutcomeKind] = {
    "merged_reverted": OutcomeKind.MERGED_REVERTED,
    "merged-reverted": OutcomeKind.MERGED_REVERTED,
    "reverted": OutcomeKind.MERGED_REVERTED,
    "reverted_merge": OutcomeKind.MERGED_REVERTED,
    "undo-a-job": OutcomeKind.MERGED_REVERTED,
    "undo_a_job": OutcomeKind.MERGED_REVERTED,
    "false_merge": OutcomeKind.MERGED_REVERTED,
    "false-merge": OutcomeKind.MERGED_REVERTED,
    "wrong_merge": OutcomeKind.MERGED_REVERTED,
    "bad": OutcomeKind.MERGED_REVERTED,
    "bad_merge": OutcomeKind.MERGED_REVERTED,
    "held_overridden": OutcomeKind.HELD_OVERRIDDEN,
    "held-overridden": OutcomeKind.HELD_OVERRIDDEN,
    "overridden": OutcomeKind.HELD_OVERRIDDEN,
    "override": OutcomeKind.HELD_OVERRIDDEN,
    "overridden_hold": OutcomeKind.HELD_OVERRIDDEN,
    "false_hold": OutcomeKind.HELD_OVERRIDDEN,
    "false-hold": OutcomeKind.HELD_OVERRIDDEN,
    "held_fixed": OutcomeKind.HELD_FIXED,
    "held-fixed": OutcomeKind.HELD_FIXED,
    "confirmed_hold": OutcomeKind.HELD_FIXED,
    "confirmed-hold": OutcomeKind.HELD_FIXED,
    "fix_resolved": OutcomeKind.HELD_FIXED,
    "fixed": OutcomeKind.HELD_FIXED,
    "gate_held": OutcomeKind.HELD_FIXED,
    "gate-held": OutcomeKind.HELD_FIXED,
    "merged_good": OutcomeKind.MERGED_GOOD,
    "merged-good": OutcomeKind.MERGED_GOOD,
    "good": OutcomeKind.MERGED_GOOD,
    "confirmed_merge": OutcomeKind.MERGED_GOOD,
    "confirmed-merge": OutcomeKind.MERGED_GOOD,
    "good_merge": OutcomeKind.MERGED_GOOD,
    "unlabeled": OutcomeKind.UNLABELED,
    "pending": OutcomeKind.UNLABELED,
    "none": OutcomeKind.UNLABELED,
}


def normalize_outcome(raw: str | OutcomeKind | None) -> OutcomeKind:
    """Normalize a raw caller outcome string or alias to a canonical ``OutcomeKind``."""
    if raw is None:
        return OutcomeKind.UNLABELED
    if isinstance(raw, OutcomeKind):
        return raw
    key = raw.strip().lower()
    if not key:
        return OutcomeKind.UNLABELED
    if key in _OUTCOME_ALIASES:
        return _OUTCOME_ALIASES[key]
    allowed = ", ".join(kind.value for kind in OutcomeKind)
    raise ValueError(f"Unknown outcome {raw!r}; expected one of: {allowed}")


class FeedbackRecord(BaseModel):
    """Normalized historical request and audit outcome emitted by any feedback adapter."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    source_id: str = ""
    caller: str = ""
    repo: str = ""
    request: CheckRequest
    outcome: OutcomeKind = OutcomeKind.UNLABELED
    expected_reason: HoldReason | None = None
    expected_quote: Quote | None = None
    observed_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _align_request_identity(self) -> FeedbackRecord:
        if not self.source_id:
            self.source_id = self.request.source_id
        elif self.source_id != self.request.source_id:
            raise ValueError(
                f"FeedbackRecord.source_id ({self.source_id!r}) must match "
                f"request.source_id ({self.request.source_id!r})"
            )
        if not self.caller:
            self.caller = self.request.caller
        if not self.repo:
            self.repo = self.request.repo
        return self


class FeedbackAdapter(ABC):
    """Pluggable read-only feedback ingestion interface."""

    name: str

    @abstractmethod
    def load_records(self) -> list[FeedbackRecord]:
        """Read historical requests and outcomes without mutating caller state."""
