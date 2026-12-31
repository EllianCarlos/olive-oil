"""Pluggable feedback ingestion adapters for Olive Oil."""

from olive_oil.adapters.base import (
    OUTCOME_PRECEDENCE,
    FeedbackAdapter,
    FeedbackRecord,
    OutcomeKind,
    normalize_outcome,
)
from olive_oil.adapters.jsonl import (
    JsonlFeedbackAdapter,
    JsonlFeedbackRow,
    load_replay_requests_from_jsonl,
)
from olive_oil.adapters.pizza_delivery import (
    PizzaDeliveryAdapter,
    resolve_pizza_delivery_db_path,
)

__all__ = [
    "OUTCOME_PRECEDENCE",
    "FeedbackAdapter",
    "FeedbackRecord",
    "JsonlFeedbackAdapter",
    "JsonlFeedbackRow",
    "OutcomeKind",
    "PizzaDeliveryAdapter",
    "load_replay_requests_from_jsonl",
    "normalize_outcome",
    "resolve_pizza_delivery_db_path",
]
