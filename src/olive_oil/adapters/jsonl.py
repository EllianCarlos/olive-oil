"""Generic JSONL feedback ingestion and replay adapter.

Documented JSONL row schema (one JSON object per line)::

    {
      "schema_version": 1,
      "source_id": "optional-matching-request-source-id",
      "outcome": "merged_reverted" | "held_overridden" | "held_fixed" | "merged_good" | "unlabeled",
      "request": { ... CheckRequest v1 ... },
      "expected_reason": "off_request" | null,
      "expected_quote": {"source": "review", "text": "..."} | null,
      "observed_at": "2026-12-31T12:00:00Z" | null,
      "metadata": {}
    }

Outcome aliases (such as ``reverted``, ``undo-a-job``, ``overridden``, ``false_hold``,
``confirmed_hold``, and ``good``) are normalized via ``normalize_outcome``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from olive_oil.adapters.base import (
    FeedbackAdapter,
    FeedbackRecord,
    OutcomeKind,
    normalize_outcome,
)
from olive_oil.schema import CheckRequest, HoldReason, Quote

__all__ = [
    "JsonlFeedbackAdapter",
    "JsonlFeedbackRow",
    "load_replay_requests_from_jsonl",
]


class JsonlFeedbackRow(BaseModel):
    """Validated generic caller JSONL outcome record."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    source_id: str | None = None
    outcome: OutcomeKind
    request: CheckRequest
    expected_reason: HoldReason | None = None
    expected_quote: Quote | None = None
    observed_at: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("outcome", mode="before")
    @classmethod
    def _coerce_outcome(cls, value: Any) -> OutcomeKind:
        if value is None or isinstance(value, (str, OutcomeKind)):
            return normalize_outcome(value)
        raise ValueError(f"Invalid outcome value: {value!r}")

    def to_feedback_record(self) -> FeedbackRecord:
        return FeedbackRecord(
            schema_version=1,
            source_id=self.source_id or self.request.source_id,
            caller=self.request.caller,
            repo=self.request.repo,
            request=self.request,
            outcome=self.outcome,
            expected_reason=self.expected_reason,
            expected_quote=self.expected_quote,
            observed_at=self.observed_at,
            metadata=dict(self.metadata),
        )


def _iter_jsonl_objects(path: Path) -> list[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        raise FileNotFoundError(f"JSONL feedback file not found: {path}")
    items: list[tuple[int, dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Expected JSON object at {path}:{line_no}, got {type(parsed).__name__}"
                )
            items.append((line_no, parsed))
    return items


class JsonlFeedbackAdapter(FeedbackAdapter):
    """Read-only adapter for generic caller feedback JSONL files."""

    name = "jsonl"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()

    def load_records(self) -> list[FeedbackRecord]:
        records: list[FeedbackRecord] = []
        for line_no, raw in _iter_jsonl_objects(self.path):
            try:
                row = JsonlFeedbackRow.model_validate(raw)
                records.append(row.to_feedback_record())
            except (ValidationError, ValueError) as exc:
                raise ValueError(
                    f"Invalid JSONL feedback row at {self.path}:{line_no}: {exc}"
                ) from exc
        return records


def load_replay_requests_from_jsonl(path: str | Path) -> list[FeedbackRecord]:
    """Load replayable records from CheckRequest, JsonlFeedbackRow, or ReplayBuffer JSONL."""
    resolved = Path(path).expanduser()
    records: list[FeedbackRecord] = []

    for line_no, raw in _iter_jsonl_objects(resolved):
        try:
            nested_req = raw.get("request")
            if isinstance(nested_req, dict):
                req = CheckRequest.model_validate(nested_req)
                raw_outcome = raw.get("outcome")
                outcome = (
                    normalize_outcome(raw_outcome)
                    if isinstance(raw_outcome, (str, OutcomeKind)) or raw_outcome is None
                    else OutcomeKind.UNLABELED
                )
                exp_reason = (
                    HoldReason(raw["expected_reason"])
                    if raw.get("expected_reason") is not None
                    else None
                )
                exp_quote = (
                    Quote.model_validate(raw["expected_quote"])
                    if raw.get("expected_quote") is not None
                    else None
                )
                raw_meta = raw.get("metadata")
                metadata = dict(raw_meta) if isinstance(raw_meta, dict) else {}
                observed_at = raw.get("observed_at")
                records.append(
                    FeedbackRecord(
                        schema_version=1,
                        source_id=str(raw.get("source_id") or req.source_id),
                        caller=req.caller,
                        repo=req.repo,
                        request=req,
                        outcome=outcome,
                        expected_reason=exp_reason,
                        expected_quote=exp_quote,
                        observed_at=observed_at if isinstance(observed_at, str) else None,
                        metadata=metadata,
                    )
                )
            else:
                req = CheckRequest.model_validate(raw)
                records.append(
                    FeedbackRecord(
                        schema_version=1,
                        source_id=req.source_id,
                        caller=req.caller,
                        repo=req.repo,
                        request=req,
                        outcome=OutcomeKind.UNLABELED,
                    )
                )
        except (ValidationError, ValueError) as exc:
            raise ValueError(f"Invalid replay JSONL row at {resolved}:{line_no}: {exc}") from exc

    return records
