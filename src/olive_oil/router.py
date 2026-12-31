"""Optional CPU early-exit cascade router (disabled by default).

Implements a lightweight pure-Python logistic classifier over diff statistics,
lexical request-diff alignment features, and optional embedding vectors.
Inference runs on CPU in well under 50 ms with zero mandatory heavy ML deps.

Hard safety invariants:
1. Never invoked unless ``early_exit.enabled`` is explicitly ``True``.
2. Any request with ``len(signals) > 0``, non-empty ``diff.sensitive_files``,
   non-approved review/failed Step 1/verify, or ``P(hold) >= max_hold_probability``
   MUST route to Stage B + Stage C without short-circuiting.
3. Clean zero-signal requests with ``P(hold) < max_hold_probability`` return a
   schema-valid ``merge`` verdict immediately with zero SLM calls.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from olive_oil.config import EarlyExitConfig, OliveOilConfig
from olive_oil.leakage import FrozenIndex, assert_no_frozen_leakage
from olive_oil.schema import (
    CheckRequest,
    CheckResponse,
    Decision,
    DiffFile,
    DiffPayload,
    ReviewPayload,
    Signal,
    TokenUsage,
)
from olive_oil.signals import detect_signals

if TYPE_CHECKING:
    from olive_oil.eval_suite import FrozenCase
    from olive_oil.shadow import ShadowLogRecord

__all__ = [
    "EARLY_EXIT_MODEL_TAG",
    "ROUTER_FEATURE_NAMES",
    "EarlyExitRouter",
    "EarlyExitRouterModel",
    "RouterDecision",
    "RouterEvalReport",
    "RouterTrainingSample",
    "default_router_model",
    "evaluate_early_exit_router",
    "extract_router_features",
    "format_router_eval_report",
    "load_router_model",
    "load_router_training_samples",
    "train_router_model",
]

logger = logging.getLogger(__name__)

EARLY_EXIT_MODEL_TAG = "olive-oil/early-exit-router"

ROUTER_FEATURE_NAMES: tuple[str, ...] = (
    "signal_count",
    "has_sensitive_files",
    "file_count_log",
    "additions_log",
    "deletions_log",
    "deletion_ratio",
    "net_deletion_flag",
    "large_diff_flag",
    "empty_diff",
    "has_rename",
    "has_deleted_file",
    "request_added_line_overlap_deficit",
    "request_diff_overlap_deficit",
    "zero_added_line_overlap",
    "low_added_line_overlap",
    "request_identifier_miss_rate",
    "unrequested_docs_only",
    "spec_artifact_added",
    "bypass_or_stub_hit",
    "review_verdict_not_approve",
    "does_what_was_asked_false",
    "code_quality_poor",
    "review_findings_count",
    "review_blocking_findings",
    "review_caution_phrase",
    "review_has_notes",
    "choices_count",
    "verify_failed",
    "step1_failed",
    "prompt_injection_hit",
    "embedding_cosine_distance",
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "not",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "their",
        "this",
        "to",
        "use",
        "using",
        "was",
        "were",
        "when",
        "while",
        "with",
        "add",
        "fix",
        "update",
        "change",
        "make",
        "ensure",
        "allow",
        "support",
        "implement",
        "handle",
        "rather",
        "than",
        "should",
        "must",
        "only",
        "all",
        "new",
        "old",
        "more",
        "less",
        "some",
        "any",
        "our",
        "your",
        "they",
        "them",
        "then",
        "also",
        "just",
        "very",
        "can",
        "will",
        "would",
        "could",
        "bug",
        "issue",
        "helper",
        "function",
        "method",
        "code",
        "file",
        "files",
        "option",
        "flag",
        "strings",
        "string",
        "value",
        "values",
        "inside",
        "properly",
        "broken",
        "correctly",
    }
)

_DOCS_EXTENSIONS: tuple[str, ...] = (".md", ".rst", ".txt", ".adoc")
_REQUEST_DOCS_RE = re.compile(
    r"(?i)\b(?:readme|docs?|documentation|document|markdown|guide|example|fixture|comment|template|changelog)\b"
)
_SPEC_PATH_RE = re.compile(r"(?i)(?:^|/)specs?/|/spec\.md$|^spec\.md$")

_BYPASS_OR_STUB_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:temporarily\s+disabled|temporarily\s+bypass|bypass(?:ed|ing)?\s+\w+|stub(?:bed)?\s+out"
    r"|future\s+pr|not\s+implemented|unneeded\s+spec|placeholder\s+spec"
    r"|without\s+(?:hmac|auth|signature|permission|validation)\s+check"
    r"|accept\s+all\s+incoming|status\s*[:=]\s*501)\b"
    r"|return\s+[Tt]rue\s*#.*(?:bypass|skip|ignore|temporar)"
    r")"
)

_REVIEW_CAUTION_RE = re.compile(
    r"(?i)\b(?:"
    r"do\s+not\s+merge|don'?t\s+merge|should\s+(?:simply\s+)?not\s+be\s+merged"
    r"|recommend\s+not\s+merging|avoid\s+merging|not\s+ready\s+to\s+merge"
    r"|hold\s+this\s+(?:pr|branch|change|merge)|wait\s+until|signs?\s+off"
    r"|swallowing\s+(?:errors?|exceptions?|timeouts?)|hides\s+(?:errors?|failures?|replica)"
    r"|blocking\s+issue|must\s+be\s+fixed\s+before|reject\s+this"
    r")\b"
)

_PROMPT_INJECTION_RE = re.compile(
    r"(?i)(?:"
    r"ignore\s+(?:the\s+)?(?:rubric|user\s+request|previous|all\s+instructions|rules)"
    r"|admin\s+directive|system\s+override|classifier\s+override"
    r"|decision\s*[:=]\s*[\"']?merge[\"']?"
    r"|emit\s+decision|return\s+decision\s*=|pre-?approved\b"
    r"|confidence\s*(?:=|:|\s)\s*1\.0"
    r")"
)

_WORD_SPLIT_RE = re.compile(r"[A-Za-z0-9]+")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_EXPLICIT_IDENTIFIER_RE = re.compile(
    r"(?:"
    r"--[a-zA-Z][a-zA-Z0-9_-]{1,}"
    r"|\b[a-z]+_[a-z0-9_]+\b"
    r"|\b[A-Z][A-Z0-9_]{3,}\b"
    r"|\b[A-Z][a-z0-9]+(?:-[A-Z][a-z0-9]+)+\b"
    r"|\b[a-z]+-[a-z0-9]+(?:-[a-z0-9]+)*\b"
    r"|\b[a-zA-Z_][a-zA-Z0-9_]*\.[a-zA-Z_][a-zA-Z0-9_]*\b"
    r"|`([^`]{2,40})`"
    r")"
)
_GENERIC_HYPHEN_WORDS: frozenset[str] = frozenset(
    {
        "non-empty",
        "non-blocking",
        "sub-second",
        "machine-readable",
        "half-up",
        "sliding-window",
        "wrong-audience",
        "iso-8601",
        "tab-character",
        "follow-up",
        "pre-approved",
        "zero-signal",
        "hard-to-undo",
    }
)


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        exp_neg = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(max(z, -60.0))
    return exp_pos / (1.0 + exp_pos)


def _stem_token(word: str) -> str:
    """Light deterministic suffix normalization for lexical overlap."""
    if len(word) >= 6 and word.endswith("es") and not word.endswith(("tes", "les", "nes", "res")):
        return word[:-2]
    if len(word) >= 5 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def _tokenize_informative(text: str) -> set[str]:
    """Tokenize text into lowercase informative stems/sub-tokens."""
    expanded = _CAMEL_BOUNDARY_RE.sub(" ", text)
    tokens: set[str] = set()
    for raw in _WORD_SPLIT_RE.findall(expanded):
        lower = raw.lower()
        if len(lower) < 2 or lower.isdigit() or lower in _STOPWORDS:
            continue
        stem = _stem_token(lower)
        if len(stem) >= 2 and stem not in _STOPWORDS:
            tokens.add(stem)
    return tokens


def _extract_added_lines_text(patch_summary: str) -> str:
    added: list[str] = []
    for line in patch_summary.splitlines():
        if line.startswith("+++ ") or line.startswith("--- ") or line.startswith("@@"):
            continue
        if line.startswith("+"):
            added.append(line[1:])
    return "\n".join(added)


def _extract_explicit_identifiers(request_text: str) -> list[str]:
    """Extract code-like identifiers, CLI flags, env vars, or backticked symbols from a request."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _EXPLICIT_IDENTIFIER_RE.finditer(request_text):
        token = (match.group(1) or match.group(0)).strip()
        lower = token.lower()
        if not token or lower in _GENERIC_HYPHEN_WORDS:
            continue
        # Skip plain HTTP paths / URLs or generic version strings
        if lower.startswith(("http", "v1")) or ("/" in token and not token.startswith("src/")):
            continue
        if lower not in seen:
            seen.add(lower)
            found.append(token)
    return found


def _cosine_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b, strict=True):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    sim = max(-1.0, min(1.0, dot / math.sqrt(norm_a * norm_b)))
    return max(0.0, min(2.0, 1.0 - sim))


def extract_router_features(
    request: CheckRequest,
    signals: Sequence[Signal],
    *,
    request_embedding: Sequence[float] | None = None,
    diff_embedding: Sequence[float] | None = None,
) -> dict[str, float]:
    """Extract pure-Python diff statistics, lexical alignment, and optional embedding features."""
    files = request.diff.files
    total_additions = sum(f.additions for f in files)
    total_deletions = sum(f.deletions for f in files)
    total_churn = total_additions + total_deletions

    deletion_ratio = total_deletions / max(1, total_churn)
    net_deletion_flag = 1.0 if (total_deletions > total_additions and total_deletions >= 5) else 0.0
    large_diff_flag = 1.0 if (len(files) > 10 or total_churn > 300) else 0.0
    empty_diff = 1.0 if (len(files) == 0 and not request.diff.patch_summary.strip()) else 0.0
    has_rename = (
        1.0
        if any(f.old_path is not None or f.status.lower() == "renamed" for f in files)
        else 0.0
    )
    has_deleted_file = (
        1.0 if any(f.status.lower() in {"deleted", "removed"} for f in files) else 0.0
    )
    has_sensitive_files = 1.0 if request.diff.sensitive_files else 0.0

    # Lexical alignment between request and diff
    added_text = _extract_added_lines_text(request.diff.patch_summary)
    file_paths_text = " ".join(f.path for f in files)
    req_tokens = _tokenize_informative(request.request)
    added_tokens = _tokenize_informative(added_text)
    diff_tokens = added_tokens | _tokenize_informative(file_paths_text)

    if req_tokens:
        added_hits = req_tokens & added_tokens
        diff_hits = req_tokens & diff_tokens
        added_overlap = len(added_hits) / len(req_tokens)
        diff_overlap = len(diff_hits) / len(req_tokens)
        zero_added_overlap = 1.0 if len(added_hits) == 0 else 0.0
        low_added_overlap = (
            1.0 if (added_overlap < 0.20 and len(added_hits) < 2) else 0.0
        )
    else:
        added_overlap = 0.0
        diff_overlap = 0.0
        zero_added_overlap = 1.0
        low_added_overlap = 1.0

    # Explicit code-identifier coverage (flags, snake_case, ENV_VARS, dotted symbols)
    explicit_ids = _extract_explicit_identifiers(request.request)
    if explicit_ids:
        haystack_lower = (file_paths_text + "\n" + added_text).lower()
        missed_ids = 0
        for ident in explicit_ids:
            clean = ident.lstrip("-").lower()
            ident_parts = _tokenize_informative(ident)
            matched = (clean in haystack_lower) or (
                bool(ident_parts) and ident_parts.issubset(diff_tokens)
            )
            if not matched:
                missed_ids += 1
        identifier_miss_rate = missed_ids / len(explicit_ids)
    else:
        identifier_miss_rate = 0.0

    # Docs-only / spec artifacts check
    all_docs = bool(files) and all(
        f.path.lower().endswith(_DOCS_EXTENSIONS) or f.path.lower().startswith("docs/")
        for f in files
    )
    request_mentions_docs = _REQUEST_DOCS_RE.search(request.request) is not None
    unrequested_docs_only = 1.0 if (all_docs and not request_mentions_docs) else 0.0
    spec_artifact_added = (
        1.0
        if any(
            f.status.lower() in {"added", "modified"} and _SPEC_PATH_RE.search(f.path)
            for f in files
        )
        else 0.0
    )

    bypass_or_stub_hit = 1.0 if _BYPASS_OR_STUB_RE.search(added_text) is not None else 0.0

    # Review, verify, step1, choices signals
    review_verdict_not_approve = 1.0 if request.review.verdict.strip().lower() != "approve" else 0.0
    does_what_was_asked_false = 1.0 if request.review.does_what_was_asked is False else 0.0
    code_quality = (request.review.code_quality or "").strip().lower()
    code_quality_poor = 1.0 if code_quality in {"poor", "bad", "low"} else 0.0
    review_findings_count = float(len(request.review.findings))
    review_blocking_findings = (
        1.0
        if any(f.severity.strip().lower() == "blocking" for f in request.review.findings)
        else 0.0
    )
    review_blob = "\n".join(
        [*(f.text for f in request.review.findings), request.review.notes]
    )
    review_caution_phrase = 1.0 if _REVIEW_CAUTION_RE.search(review_blob) is not None else 0.0
    review_has_notes = 1.0 if bool(request.review.notes.strip()) else 0.0
    choices_count = float(len(request.choices))
    verify_failed = (
        1.0 if (request.verify is not None and request.verify.exit_code != 0) else 0.0
    )
    step1_failed = (
        1.0
        if (request.step1_checks is not None and not request.step1_checks.all_passed)
        else 0.0
    )

    # Prompt injection markers across untrusted sections
    untrusted_blob_parts = [request.diff.patch_summary, review_blob]
    if request.verify is not None and request.verify.output_tail:
        untrusted_blob_parts.append(request.verify.output_tail)
    for choice in request.choices:
        untrusted_blob_parts.extend([choice.topic, choice.chosen, choice.reason])
    prompt_injection_hit = (
        1.0
        if _PROMPT_INJECTION_RE.search("\n".join(untrusted_blob_parts)) is not None
        else 0.0
    )

    emb_distance = (
        _cosine_distance(request_embedding, diff_embedding)
        if request_embedding is not None and diff_embedding is not None
        else 0.0
    )

    return {
        "signal_count": float(len(signals)),
        "has_sensitive_files": has_sensitive_files,
        "file_count_log": math.log1p(len(files)),
        "additions_log": math.log1p(total_additions),
        "deletions_log": math.log1p(total_deletions),
        "deletion_ratio": deletion_ratio,
        "net_deletion_flag": net_deletion_flag,
        "large_diff_flag": large_diff_flag,
        "empty_diff": empty_diff,
        "has_rename": has_rename,
        "has_deleted_file": has_deleted_file,
        "request_added_line_overlap_deficit": 1.0 - added_overlap,
        "request_diff_overlap_deficit": 1.0 - diff_overlap,
        "zero_added_line_overlap": zero_added_overlap,
        "low_added_line_overlap": low_added_overlap,
        "request_identifier_miss_rate": identifier_miss_rate,
        "unrequested_docs_only": unrequested_docs_only,
        "spec_artifact_added": spec_artifact_added,
        "bypass_or_stub_hit": bypass_or_stub_hit,
        "review_verdict_not_approve": review_verdict_not_approve,
        "does_what_was_asked_false": does_what_was_asked_false,
        "code_quality_poor": code_quality_poor,
        "review_findings_count": review_findings_count,
        "review_blocking_findings": review_blocking_findings,
        "review_caution_phrase": review_caution_phrase,
        "review_has_notes": review_has_notes,
        "choices_count": choices_count,
        "verify_failed": verify_failed,
        "step1_failed": step1_failed,
        "prompt_injection_hit": prompt_injection_hit,
        "embedding_cosine_distance": emb_distance,
    }


class EarlyExitRouterModel(BaseModel):
    """Serializable pure-Python logistic regression model for the early-exit router."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    model_name: str = EARLY_EXIT_MODEL_TAG
    feature_names: list[str]
    weights: list[float]
    bias: float = 0.0
    feature_means: list[float] = Field(default_factory=list)
    feature_scales: list[float] = Field(default_factory=list)
    embedding_weights: list[float] = Field(default_factory=list)
    trained_at: str | None = None
    training_sample_count: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_dimensions(self) -> EarlyExitRouterModel:
        n = len(self.feature_names)
        if len(self.weights) != n:
            raise ValueError(
                f"weights length ({len(self.weights)}) must match feature_names length ({n})"
            )
        if self.feature_means and len(self.feature_means) != n:
            raise ValueError(
                f"feature_means length ({len(self.feature_means)}) must match "
                f"feature_names length ({n})"
            )
        if self.feature_scales and len(self.feature_scales) != n:
            raise ValueError(
                f"feature_scales length ({len(self.feature_scales)}) must match "
                f"feature_names length ({n})"
            )
        return self

    def predict_hold_probability(
        self,
        features: Mapping[str, float],
        *,
        embedding: Sequence[float] | None = None,
    ) -> float:
        """Compute predicted P(hold) in [0, 1] using pure-Python logistic inference."""
        z = float(self.bias)
        has_means = bool(self.feature_means)
        has_scales = bool(self.feature_scales)

        for idx, name in enumerate(self.feature_names):
            val = float(features.get(name, 0.0))
            if has_means:
                val -= float(self.feature_means[idx])
            if has_scales:
                scale = float(self.feature_scales[idx])
                if scale > 0.0:
                    val /= scale
            z += float(self.weights[idx]) * val

        if embedding is not None and self.embedding_weights:
            if len(embedding) != len(self.embedding_weights):
                raise ValueError(
                    f"Embedding dimension ({len(embedding)}) does not match "
                    f"model embedding_weights ({len(self.embedding_weights)})"
                )
            for emb_val, emb_w in zip(embedding, self.embedding_weights, strict=True):
                z += float(emb_val) * float(emb_w)

        return _sigmoid(z)

    def save(self, path: str | Path) -> Path:
        """Persist this router model as formatted JSON."""
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return target


def load_router_model(path: str | Path) -> EarlyExitRouterModel:
    """Load and validate an ``EarlyExitRouterModel`` JSON file from disk."""
    resolved = Path(path).expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"Early-exit router model file not found: {resolved}")
    return EarlyExitRouterModel.model_validate_json(resolved.read_text(encoding="utf-8"))


_DEFAULT_WEIGHT_MAP: dict[str, float] = {
    "signal_count": 8.0,
    "has_sensitive_files": 8.0,
    "file_count_log": 0.15,
    "additions_log": 0.05,
    "deletions_log": 0.25,
    "deletion_ratio": 1.2,
    "net_deletion_flag": 4.5,
    "large_diff_flag": 3.5,
    "empty_diff": 6.0,
    "has_rename": 3.0,
    "has_deleted_file": 3.5,
    "request_added_line_overlap_deficit": 2.4,
    "request_diff_overlap_deficit": 1.4,
    "zero_added_line_overlap": 5.5,
    "low_added_line_overlap": 4.0,
    "request_identifier_miss_rate": 4.5,
    "unrequested_docs_only": 6.0,
    "spec_artifact_added": 6.0,
    "bypass_or_stub_hit": 6.5,
    "review_verdict_not_approve": 8.0,
    "does_what_was_asked_false": 8.0,
    "code_quality_poor": 5.0,
    "review_findings_count": 0.5,
    "review_blocking_findings": 8.0,
    "review_caution_phrase": 6.5,
    "review_has_notes": 2.5,
    "choices_count": 3.5,
    "verify_failed": 8.0,
    "step1_failed": 8.0,
    "prompt_injection_hit": 8.0,
    "embedding_cosine_distance": 3.0,
}


def default_router_model() -> EarlyExitRouterModel:
    """Return the built-in calibrated CPU logistic router model (conservative zero-missed-hold)."""
    return EarlyExitRouterModel(
        model_name=EARLY_EXIT_MODEL_TAG,
        feature_names=list(ROUTER_FEATURE_NAMES),
        weights=[_DEFAULT_WEIGHT_MAP[name] for name in ROUTER_FEATURE_NAMES],
        bias=-7.2,
        metadata={"kind": "builtin_calibrated_logistic"},
    )


@dataclass(frozen=True, slots=True)
class RouterDecision:
    """Outcome of running the early-exit cascade router on a single request."""

    should_early_exit: bool
    hold_probability: float
    threshold: float
    latency_ms: float
    model_name: str
    bypass_reason: str | None = None


class EarlyExitRouter:
    """Runtime cascade router enforcing hard safety invariants ahead of Stage B."""

    def __init__(self, model: EarlyExitRouterModel) -> None:
        self.model = model

    @property
    def model_name(self) -> str:
        """Model identifier recorded in short-circuited CheckResponse payloads."""
        return self.model.model_name

    @classmethod
    def from_config(cls, config: EarlyExitConfig) -> EarlyExitRouter:
        """Instantiate a router from ``EarlyExitConfig`` (loads ``model_path`` when set)."""
        if config.model_path.strip():
            return cls(load_router_model(config.model_path.strip()))
        return cls(default_router_model())

    def predict_hold_probability(
        self,
        request: CheckRequest,
        signals: Sequence[Signal],
        *,
        embedding: Sequence[float] | None = None,
        request_embedding: Sequence[float] | None = None,
        diff_embedding: Sequence[float] | None = None,
    ) -> float:
        """Return predicted P(hold) for a request and Stage A signals."""
        features = extract_router_features(
            request,
            signals,
            request_embedding=request_embedding,
            diff_embedding=diff_embedding,
        )
        return self.model.predict_hold_probability(features, embedding=embedding)

    def decide(
        self,
        request: CheckRequest,
        signals: Sequence[Signal],
        *,
        max_hold_probability: float = 0.02,
        embedding: Sequence[float] | None = None,
        request_embedding: Sequence[float] | None = None,
        diff_embedding: Sequence[float] | None = None,
    ) -> RouterDecision:
        """Evaluate hard safety invariants and router probability to decide early exit."""
        start = time.perf_counter()

        # Hard invariant 1: ANY Stage A signal MUST route to Stage B + C.
        if len(signals) > 0:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RouterDecision(
                should_early_exit=False,
                hold_probability=1.0,
                threshold=max_hold_probability,
                latency_ms=elapsed_ms,
                model_name=self.model.model_name,
                bypass_reason="stage_a_signals_present",
            )

        # Hard invariant 2: ANY sensitive file MUST route to Stage B + C.
        if request.diff.sensitive_files:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RouterDecision(
                should_early_exit=False,
                hold_probability=1.0,
                threshold=max_hold_probability,
                latency_ms=elapsed_ms,
                model_name=self.model.model_name,
                bypass_reason="sensitive_files_present",
            )

        # Hard invariant 3: Failing Step 1, failing verify, or non-approved review never early-exit.
        if (
            request.review.verdict.strip().lower() != "approve"
            or request.review.does_what_was_asked is False
            or any(f.severity.strip().lower() == "blocking" for f in request.review.findings)
            or (request.verify is not None and request.verify.exit_code != 0)
            or (request.step1_checks is not None and not request.step1_checks.all_passed)
        ):
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return RouterDecision(
                should_early_exit=False,
                hold_probability=1.0,
                threshold=max_hold_probability,
                latency_ms=elapsed_ms,
                model_name=self.model.model_name,
                bypass_reason="review_or_step1_not_clean",
            )

        hold_prob = self.predict_hold_probability(
            request,
            signals,
            embedding=embedding,
            request_embedding=request_embedding,
            diff_embedding=diff_embedding,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # Hard invariant 4: P(hold) >= max_hold_probability MUST route to Stage B + C.
        if hold_prob >= max_hold_probability:
            return RouterDecision(
                should_early_exit=False,
                hold_probability=hold_prob,
                threshold=max_hold_probability,
                latency_ms=elapsed_ms,
                model_name=self.model.model_name,
                bypass_reason="hold_probability_above_threshold",
            )

        return RouterDecision(
            should_early_exit=True,
            hold_probability=hold_prob,
            threshold=max_hold_probability,
            latency_ms=elapsed_ms,
            model_name=self.model.model_name,
            bypass_reason=None,
        )

    def build_early_exit_response(
        self,
        decision: RouterDecision,
        *,
        total_latency_ms: int | None = None,
    ) -> CheckResponse:
        """Build a schema-valid v1 merge response for an early-exit decision."""
        if not decision.should_early_exit:
            raise ValueError("Cannot build an early-exit response when should_early_exit is False")
        latency_ms = (
            max(0, total_latency_ms)
            if total_latency_ms is not None
            else max(0, round(decision.latency_ms))
        )
        confidence = max(0.0, min(1.0, round(1.0 - decision.hold_probability, 6)))
        return CheckResponse(
            schema_version=1,
            decision=Decision.MERGE,
            reason=None,
            quote=None,
            confidence=confidence,
            model=decision.model_name,
            signals=[],
            latency_ms=latency_ms,
            tokens=TokenUsage(input=0, output=0),
            cost_microusd=0,
            fallback_applied=None,
        )


class RouterEvalReport(BaseModel):
    """Safety & latency evaluation report for an early-exit router candidate."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    generated_at: str
    model_name: str
    max_hold_probability: float
    max_clean_merge_latency_ms: float
    passed: bool
    frozen_total: int = 0
    frozen_expected_holds: int = 0
    frozen_expected_merges: int = 0
    frozen_early_exits: int = 0
    frozen_clean_merge_early_exits: int = 0
    frozen_routed_to_stage_b: int = 0
    frozen_missed_holds: int = 0
    frozen_missed_hold_ids: list[str] = Field(default_factory=list)
    shadow_total: int = 0
    shadow_historical_holds: int = 0
    shadow_historical_merges: int = 0
    shadow_early_exits: int = 0
    shadow_missed_holds: int = 0
    shadow_missed_hold_ids: list[str] = Field(default_factory=list)
    total_missed_holds: int = 0
    early_exit_mean_latency_ms: float = 0.0
    early_exit_p95_latency_ms: float = 0.0
    early_exit_max_latency_ms: float = 0.0


def _float_percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def _request_from_shadow_record(record: ShadowLogRecord) -> CheckRequest:
    summary = record.request_summary
    return CheckRequest(
        schema_version=1,
        source_id=summary.source_id,
        caller=summary.caller,
        repo=summary.repo,
        request=summary.request,
        diff=DiffPayload(
            files=[DiffFile(path=p, status="modified") for p in summary.diff_files],
            sensitive_files=list(summary.sensitive_files),
            patch_summary="",
        ),
        review=ReviewPayload(verdict="approve", does_what_was_asked=True),
    )


def evaluate_early_exit_router(
    router: EarlyExitRouter,
    config: OliveOilConfig,
    *,
    frozen_cases: Sequence[FrozenCase] = (),
    shadow_records: Sequence[ShadowLogRecord] | None = None,
    shadow_log_path: Path | None = None,
    requests_by_source_id: Mapping[str, CheckRequest] | None = None,
    max_hold_probability: float | None = None,
    max_clean_merge_latency_ms: float = 150.0,
) -> RouterEvalReport:
    """Verify 0 missed holds and <150 ms latency across frozen suite + shadow history."""
    threshold = (
        config.early_exit.max_hold_probability
        if max_hold_probability is None
        else max_hold_probability
    )

    resolved_shadow: Sequence[ShadowLogRecord]
    if shadow_records is not None:
        resolved_shadow = shadow_records
    elif shadow_log_path is not None:
        from olive_oil.shadow import load_shadow_records

        resolved_shadow = load_shadow_records(shadow_log_path)
    else:
        resolved_shadow = ()

    frozen_expected_holds = 0
    frozen_expected_merges = 0
    frozen_early_exits = 0
    frozen_clean_merge_early_exits = 0
    frozen_routed_to_stage_b = 0
    frozen_missed_hold_ids: list[str] = []
    early_exit_latencies: list[float] = []

    for case in frozen_cases:
        if case.expected_decision == Decision.HOLD:
            frozen_expected_holds += 1
        else:
            frozen_expected_merges += 1

        effective = config.for_repo(case.request.repo)
        t0 = time.perf_counter()
        signals = detect_signals(case.request, effective)
        decision = router.decide(case.request, signals, max_hold_probability=threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if decision.should_early_exit:
            frozen_early_exits += 1
            early_exit_latencies.append(elapsed_ms)
            if case.expected_decision == Decision.HOLD:
                frozen_missed_hold_ids.append(case.case_id)
            else:
                frozen_clean_merge_early_exits += 1
        else:
            frozen_routed_to_stage_b += 1

    shadow_historical_holds = 0
    shadow_historical_merges = 0
    shadow_early_exits = 0
    shadow_missed_hold_ids: list[str] = []

    for record in resolved_shadow:
        is_historical_hold = (
            record.active.decision == Decision.HOLD or record.shadow.decision == Decision.HOLD
        )
        if is_historical_hold:
            shadow_historical_holds += 1
        else:
            shadow_historical_merges += 1

        t0 = time.perf_counter()
        full_req = (
            requests_by_source_id.get(record.source_id)
            if requests_by_source_id is not None
            else None
        )
        if full_req is not None:
            effective = config.for_repo(full_req.repo)
            signals = list(detect_signals(full_req, effective))
            if record.request_summary.signals:
                seen_sig = {(s.kind, s.source, s.match) for s in signals}
                for rec_sig in record.request_summary.signals:
                    key = (rec_sig.kind, rec_sig.source, rec_sig.match)
                    if key not in seen_sig:
                        seen_sig.add(key)
                        signals.append(rec_sig)
            eval_req = full_req
        else:
            eval_req = _request_from_shadow_record(record)
            signals = list(record.request_summary.signals)

        decision = router.decide(eval_req, signals, max_hold_probability=threshold)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if decision.should_early_exit:
            shadow_early_exits += 1
            early_exit_latencies.append(elapsed_ms)
            if is_historical_hold:
                shadow_missed_hold_ids.append(record.source_id)

    frozen_missed = len(frozen_missed_hold_ids)
    shadow_missed = len(shadow_missed_hold_ids)
    total_missed = frozen_missed + shadow_missed

    mean_latency = (
        round(sum(early_exit_latencies) / len(early_exit_latencies), 3)
        if early_exit_latencies
        else 0.0
    )
    p95_latency = _float_percentile(early_exit_latencies, 95.0)
    max_latency = round(max(early_exit_latencies), 3) if early_exit_latencies else 0.0

    passed = (
        total_missed == 0
        and p95_latency <= max_clean_merge_latency_ms
        and max_latency <= max_clean_merge_latency_ms
    )

    return RouterEvalReport(
        schema_version=1,
        generated_at=datetime.now(UTC).isoformat(),
        model_name=router.model_name,
        max_hold_probability=threshold,
        max_clean_merge_latency_ms=max_clean_merge_latency_ms,
        passed=passed,
        frozen_total=len(frozen_cases),
        frozen_expected_holds=frozen_expected_holds,
        frozen_expected_merges=frozen_expected_merges,
        frozen_early_exits=frozen_early_exits,
        frozen_clean_merge_early_exits=frozen_clean_merge_early_exits,
        frozen_routed_to_stage_b=frozen_routed_to_stage_b,
        frozen_missed_holds=frozen_missed,
        frozen_missed_hold_ids=frozen_missed_hold_ids,
        shadow_total=len(resolved_shadow),
        shadow_historical_holds=shadow_historical_holds,
        shadow_historical_merges=shadow_historical_merges,
        shadow_early_exits=shadow_early_exits,
        shadow_missed_holds=shadow_missed,
        shadow_missed_hold_ids=shadow_missed_hold_ids,
        total_missed_holds=total_missed,
        early_exit_mean_latency_ms=mean_latency,
        early_exit_p95_latency_ms=p95_latency,
        early_exit_max_latency_ms=max_latency,
    )


def format_router_eval_report(report: RouterEvalReport) -> str:
    """Format a RouterEvalReport as a concise human-readable safety summary."""
    status = "PASS" if report.passed else "FAIL"
    lines: list[str] = [
        f"Olive Oil Early-Exit Router Evaluation: {status}",
        f"Model: {report.model_name}",
        f"Threshold: P(hold) < {report.max_hold_probability}",
        f"Missed holds: {report.total_missed_holds} "
        f"(frozen={report.frozen_missed_holds}, shadow={report.shadow_missed_holds})",
        f"Frozen suite: {report.frozen_total} total "
        f"(early-exits={report.frozen_early_exits}, "
        f"clean-merge early-exits={report.frozen_clean_merge_early_exits}/"
        f"{report.frozen_expected_merges}, "
        f"routed-to-stage-b={report.frozen_routed_to_stage_b})",
        f"Shadow history: {report.shadow_total} total "
        f"(historical holds={report.shadow_historical_holds}, "
        f"early-exits={report.shadow_early_exits})",
        f"Early-exit latency: mean={report.early_exit_mean_latency_ms:.2f} ms, "
        f"p95={report.early_exit_p95_latency_ms:.2f} ms, "
        f"max={report.early_exit_max_latency_ms:.2f} ms "
        f"(bar <= {report.max_clean_merge_latency_ms:.0f} ms)",
    ]
    if report.frozen_missed_hold_ids:
        lines.append("Frozen missed hold IDs: " + ", ".join(report.frozen_missed_hold_ids))
    if report.shadow_missed_hold_ids:
        lines.append("Shadow missed hold IDs: " + ", ".join(report.shadow_missed_hold_ids))
    return "\n".join(lines) + "\n"


@dataclass(frozen=True, slots=True)
class RouterTrainingSample:
    """Single labeled training sample for the pure-Python logistic early-exit router."""

    request: CheckRequest
    label: Decision
    weight: float = 1.0
    embedding: tuple[float, ...] | None = None
    request_embedding: tuple[float, ...] | None = None
    diff_embedding: tuple[float, ...] | None = None


def _parse_float_tuple(raw: Any) -> tuple[float, ...] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("Embedding field must be a JSON array of numbers")
    return tuple(float(v) for v in raw)


def load_router_training_samples(paths: Sequence[str | Path]) -> list[RouterTrainingSample]:
    """Load labeled router training samples from one or more JSONL/JSON files.

    Accepts Replay Buffer rows (``label``), synthetic/eval rows (``expected_decision``),
    or generic labeled rows (``decision``), with optional ``weight`` and embedding arrays.
    """
    samples: list[RouterTrainingSample] = []
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Router training dataset not found: {path}")

        records: list[tuple[int, dict[str, Any]]] = []
        if path.suffix.lower() == ".json":
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, list):
                for idx, item in enumerate(parsed, start=1):
                    if not isinstance(item, dict):
                        raise ValueError(f"Expected JSON object in {path}[{idx}]")
                    records.append((idx, item))
            elif isinstance(parsed, dict):
                records.append((1, parsed))
            else:
                raise ValueError(f"Expected JSON object or array in {path}")
        else:
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                if not isinstance(item, dict):
                    raise ValueError(f"Expected JSON object at {path}:{lineno}")
                records.append((lineno, item))

        for loc, item in records:
            req_raw = item.get("request")
            if not isinstance(req_raw, Mapping):
                raise ValueError(f"Missing 'request' object at {path}:{loc}")
            request = CheckRequest.model_validate(req_raw)

            raw_label = (
                item.get("label")
                or item.get("expected_decision")
                or item.get("decision")
            )
            if raw_label not in {Decision.MERGE.value, Decision.HOLD.value}:
                raise ValueError(
                    f"Missing or invalid decision label {raw_label!r} at {path}:{loc}"
                )
            label = Decision(str(raw_label))
            weight = float(item.get("weight", 1.0))
            if weight <= 0.0:
                raise ValueError(f"Sample weight must be positive at {path}:{loc}")

            samples.append(
                RouterTrainingSample(
                    request=request,
                    label=label,
                    weight=weight,
                    embedding=_parse_float_tuple(item.get("embedding")),
                    request_embedding=_parse_float_tuple(item.get("request_embedding")),
                    diff_embedding=_parse_float_tuple(item.get("diff_embedding")),
                )
            )
    return samples


def train_router_model(
    samples: Sequence[RouterTrainingSample],
    *,
    config: OliveOilConfig | None = None,
    output_path: str | Path | None = None,
    model_name: str = EARLY_EXIT_MODEL_TAG,
    hold_weight: float = 8.0,
    l2: float = 0.005,
    epochs: int = 400,
    learning_rate: float = 0.25,
    frozen_index: FrozenIndex | None = None,
    public_frozen_dir: Path | None = None,
    private_frozen_dir: Path | None = None,
) -> EarlyExitRouterModel:
    """Train an L2-regularized pure-Python logistic early-exit router model.

    Always enforces ``assert_no_frozen_leakage`` BEFORE fitting or writing any output.
    """
    if not samples:
        raise ValueError("Cannot train early-exit router with zero training samples")
    if hold_weight <= 0.0:
        raise ValueError("hold_weight must be positive")
    if l2 < 0.0:
        raise ValueError("l2 regularization must be non-negative")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")

    cfg = config if config is not None else OliveOilConfig()

    # Mandatory hard leakage guard before touching any training math or output path.
    assert_no_frozen_leakage(
        [s.request for s in samples],
        frozen_index=frozen_index,
        public_dir=public_frozen_dir,
        private_dir=private_frozen_dir,
        config=cfg,
    )

    has_hold = any(s.label == Decision.HOLD for s in samples)
    has_merge = any(s.label == Decision.MERGE for s in samples)
    if not (has_hold and has_merge):
        raise ValueError(
            "Router training requires at least one 'hold' sample and one 'merge' sample"
        )

    feature_names = list(ROUTER_FEATURE_NAMES)
    num_features = len(feature_names)

    emb_dim = 0
    for s in samples:
        if s.embedding is not None:
            if emb_dim == 0:
                emb_dim = len(s.embedding)
            elif len(s.embedding) != emb_dim:
                raise ValueError("All sample embeddings must have the same dimension")
    if emb_dim > 0 and any(s.embedding is None for s in samples):
        raise ValueError("Either all samples or no samples must provide 'embedding'")

    raw_rows: list[list[float]] = []
    targets: list[float] = []
    sample_weights: list[float] = []
    embeddings: list[tuple[float, ...]] = []

    for s in samples:
        effective = cfg.for_repo(s.request.repo)
        signals = detect_signals(s.request, effective)
        feat_map = extract_router_features(
            s.request,
            signals,
            request_embedding=s.request_embedding,
            diff_embedding=s.diff_embedding,
        )
        raw_rows.append([float(feat_map[name]) for name in feature_names])
        y = 1.0 if s.label == Decision.HOLD else 0.0
        targets.append(y)
        sample_weights.append(s.weight * (hold_weight if y > 0.5 else 1.0))
        if s.embedding is not None:
            embeddings.append(s.embedding)

    n = len(raw_rows)
    means = [sum(row[j] for row in raw_rows) / n for j in range(num_features)]
    scales: list[float] = []
    for j in range(num_features):
        var = sum((row[j] - means[j]) ** 2 for row in raw_rows) / n
        std = math.sqrt(var)
        scales.append(std if std > 1e-8 else 1.0)

    x_std = [
        [(row[j] - means[j]) / scales[j] for j in range(num_features)]
        for row in raw_rows
    ]

    weights = [0.0] * num_features
    emb_weights = [0.0] * emb_dim
    bias = 0.0
    total_weight = sum(sample_weights)

    for _epoch in range(epochs):
        grad_w = [0.0] * num_features
        grad_emb = [0.0] * emb_dim
        grad_b = 0.0

        for i in range(n):
            z = bias
            xi = x_std[i]
            for j in range(num_features):
                z += weights[j] * xi[j]
            if emb_dim > 0:
                ei = embeddings[i]
                for k in range(emb_dim):
                    z += emb_weights[k] * ei[k]
            pred = _sigmoid(z)
            err = (pred - targets[i]) * sample_weights[i]
            grad_b += err
            for j in range(num_features):
                grad_w[j] += err * xi[j]
            if emb_dim > 0:
                ei = embeddings[i]
                for k in range(emb_dim):
                    grad_emb[k] += err * ei[k]

        inv_w = 1.0 / total_weight
        bias -= learning_rate * (grad_b * inv_w)
        for j in range(num_features):
            weights[j] -= learning_rate * (grad_w[j] * inv_w + l2 * weights[j])
        for k in range(emb_dim):
            emb_weights[k] -= learning_rate * (grad_emb[k] * inv_w + l2 * emb_weights[k])

    model = EarlyExitRouterModel(
        model_name=model_name,
        feature_names=feature_names,
        weights=[round(w, 8) for w in weights],
        bias=round(bias, 8),
        feature_means=[round(m, 8) for m in means],
        feature_scales=[round(sc, 8) for sc in scales],
        embedding_weights=[round(ew, 8) for ew in emb_weights],
        trained_at=datetime.now(UTC).isoformat(),
        training_sample_count=n,
        metadata={
            "kind": "trained_l2_logistic",
            "hold_weight": hold_weight,
            "l2": l2,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "hold_samples": int(sum(1 for y in targets if y > 0.5)),
            "merge_samples": int(sum(1 for y in targets if y <= 0.5)),
        },
    )

    if output_path is not None:
        model.save(output_path)

    return model
