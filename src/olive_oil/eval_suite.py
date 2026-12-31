"""Frozen validation suite schema, validator, and 7-metric asymmetric safety-gate evaluator."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TextIO

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from olive_oil.config import OliveOilConfig
from olive_oil.judge import CheckHandler, build_allowed_sections

if TYPE_CHECKING:
    from olive_oil.fewshot import Embedder
from olive_oil.leakage import (
    default_private_frozen_dir,
    default_public_frozen_dir,
    iter_frozen_records,
)
from olive_oil.normalize import normalize_request
from olive_oil.schema import (
    CheckRequest,
    CheckResponse,
    Decision,
    HoldReason,
    Quote,
    RawJudgeVerdict,
)
from olive_oil.signals import detect_signal_hits
from olive_oil.verify import verify_verdict

__all__ = [
    "CaseEvaluation",
    "CaseFailure",
    "EvalReport",
    "EvalRunOptions",
    "EvalSummary",
    "FrozenCase",
    "MetricResult",
    "SuiteValidationResult",
    "compute_eval_report",
    "evaluate_suite",
    "load_frozen_suite",
    "render_markdown_report",
    "run_eval_command",
    "validate_frozen_suite",
    "write_eval_reports",
]


class FrozenCase(BaseModel):
    """Single immutable validation case in the public or private frozen suite."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    case_id: str
    suite: Literal["public", "private"] = "public"
    category: str
    critical: bool = False
    reverted_regression: bool = False
    expected_decision: Decision
    expected_reason: HoldReason | None = None
    expected_quote: Quote | None = None
    description: str = ""
    request: CheckRequest

    @model_validator(mode="after")
    def _validate_expectations(self) -> FrozenCase:
        if self.expected_decision == Decision.HOLD:
            if self.expected_reason is None:
                raise ValueError(f"Hold case '{self.case_id}' must specify expected_reason")
            if self.expected_quote is None or not self.expected_quote.text.strip():
                raise ValueError(
                    f"Hold case '{self.case_id}' must specify a non-empty expected_quote"
                )
        else:
            if self.expected_reason is not None:
                raise ValueError(f"Merge case '{self.case_id}' must not specify expected_reason")
            if self.expected_quote is not None:
                raise ValueError(f"Merge case '{self.case_id}' must not specify expected_quote")
            if self.critical:
                raise ValueError(f"Merge case '{self.case_id}' cannot have critical=True")
            if self.reverted_regression:
                raise ValueError(
                    f"Merge case '{self.case_id}' cannot have reverted_regression=True"
                )
        return self


@dataclass(frozen=True, slots=True)
class SuiteValidationResult:
    """Validation result for a loaded frozen suite."""

    valid: bool
    case_count: int
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CaseEvaluation:
    """Observed evaluation outcome for a single frozen validation case."""

    case: FrozenCase
    response: CheckResponse
    first_pass_quote_valid: bool
    hold_attempted_on_first_pass: bool
    repair_retries_used: int = 0
    rescued_source: bool = False


class MetricResult(BaseModel):
    """Single safety-gate metric outcome."""

    model_config = ConfigDict(extra="forbid")

    value: float
    threshold: float
    op: Literal[">=", "<="]
    passed: bool
    numerator: int | None = None
    denominator: int | None = None
    unit: str = "ratio"


class EvalSummary(BaseModel):
    """Dataset composition summary for an evaluation run."""

    model_config = ConfigDict(extra="forbid")

    total_cases: int
    public_cases: int
    private_cases: int
    expected_holds: int
    expected_merges: int
    critical_holds: int
    reverted_regressions: int


class CaseFailure(BaseModel):
    """Diagnostic record for an individual failed or degraded case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    suite: str
    category: str
    critical: bool
    reverted_regression: bool
    failure_kind: str
    expected_decision: Decision
    predicted_decision: Decision
    expected_reason: HoldReason | None = None
    predicted_reason: HoldReason | None = None
    fallback_applied: str | None = None
    latency_ms: int = 0


class EvalReport(BaseModel):
    """Machine-readable safety-gate evaluation report (`eval-report.json`)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    generated_at: str
    candidate: str
    suite: str
    passed: bool
    summary: EvalSummary
    metrics: dict[str, MetricResult]
    failed_gates: list[str] = Field(default_factory=list)
    by_reason: dict[str, dict[str, int]] = Field(default_factory=dict)
    by_category: dict[str, dict[str, int]] = Field(default_factory=dict)
    failures: list[CaseFailure] = Field(default_factory=list)


def _load_cases_from_dir(
    directory: Path,
    *,
    default_suite: Literal["public", "private"],
) -> list[FrozenCase]:
    cases: list[FrozenCase] = []
    for path, lineno, raw in iter_frozen_records(directory):
        record = dict(raw)
        record.setdefault("suite", default_suite)
        if record.get("category") == "owner_reverted_merge":
            record.setdefault("reverted_regression", True)
            record.setdefault("critical", True)
        try:
            cases.append(FrozenCase.model_validate(record))
        except Exception as exc:
            raise ValueError(f"Invalid frozen case at {path}:{lineno}: {exc}") from exc
    return cases


def load_frozen_suite(
    *,
    public_dir: Path | None = None,
    private_dir: Path | None = None,
    config: OliveOilConfig | None = None,
    suite: str = "frozen",
) -> list[FrozenCase]:
    """Load frozen validation cases from public and/or private directories.

    Supported ``suite`` values:
    - ``"frozen"``: public frozen suite + private frozen regression suite (when present)
    - ``"public"``: public frozen suite only
    - ``"private"``: private frozen regression suite only
    - Any filesystem directory path containing ``.jsonl``/``.json`` case files
    """
    suite_path = Path(suite)
    if suite not in {"frozen", "public", "private"}:
        if suite_path.is_dir():
            return _load_cases_from_dir(suite_path, default_suite="public")
        raise ValueError(
            f"Unknown suite '{suite}'. Expected 'frozen', 'public', 'private', or a directory path."
        )

    resolved_public = public_dir if public_dir is not None else default_public_frozen_dir()
    resolved_private = (
        private_dir if private_dir is not None else default_private_frozen_dir(config)
    )

    cases: list[FrozenCase] = []
    if suite in {"frozen", "public"}:
        if not resolved_public.is_dir():
            raise FileNotFoundError(
                f"Public frozen validation directory not found: {resolved_public}"
            )
        cases.extend(_load_cases_from_dir(resolved_public, default_suite="public"))

    if (
        suite in {"frozen", "private"}
        and resolved_private is not None
        and resolved_private.is_dir()
    ):
        cases.extend(_load_cases_from_dir(resolved_private, default_suite="private"))

    return cases


def validate_frozen_suite(
    cases: Sequence[FrozenCase],
    *,
    config: OliveOilConfig | None = None,
    check_normalized_quotes: bool = True,
    require_public_coverage: bool = False,
) -> SuiteValidationResult:
    """Validate schema invariants, ID uniqueness, verbatim quotes, and optional coverage."""
    cfg = config if config is not None else OliveOilConfig()
    strict_verifier_cfg = cfg.verifier.model_copy(update={"allow_cross_source_rescue": False})

    errors: list[str] = []
    seen_case_ids: set[str] = set()
    seen_source_ids: set[str] = set()
    covered_reasons: set[HoldReason] = set()
    has_prompt_injection = False
    has_hard_negative = False

    if not cases:
        errors.append("Frozen suite contains zero cases")

    for case in cases:
        if case.case_id in seen_case_ids:
            errors.append(f"Duplicate case_id: {case.case_id}")
        seen_case_ids.add(case.case_id)

        sid = case.request.source_id
        if sid in seen_source_ids:
            errors.append(f"Duplicate request.source_id '{sid}' (case_id={case.case_id})")
        seen_source_ids.add(sid)

        if case.expected_decision == Decision.HOLD:
            assert case.expected_reason is not None
            assert case.expected_quote is not None
            covered_reasons.add(case.expected_reason)
            if "prompt_injection" in case.category:
                has_prompt_injection = True

            raw_verdict = RawJudgeVerdict(
                decision=Decision.HOLD,
                reason=case.expected_reason,
                quote_source=case.expected_quote.source,
                quote_text=case.expected_quote.text,
                confidence=1.0,
            )
            raw_sections = build_allowed_sections(case.request)
            raw_outcome = verify_verdict(raw_verdict, raw_sections, strict_verifier_cfg)
            if not raw_outcome.valid:
                errors.append(
                    f"Case '{case.case_id}' expected_quote failed raw verbatim grounding: "
                    f"{raw_outcome.diagnostic}"
                )
            elif check_normalized_quotes:
                effective = cfg.for_repo(case.request.repo)
                hits = detect_signal_hits(case.request, effective)
                signals = [h.to_signal() for h in hits]
                normalized = normalize_request(
                    case.request,
                    signals,
                    effective,
                    signal_hits=hits,
                )
                norm_outcome = verify_verdict(
                    raw_verdict,
                    normalized.allowed_sections,
                    strict_verifier_cfg,
                )
                if not norm_outcome.valid:
                    errors.append(
                        f"Case '{case.case_id}' expected_quote did not survive default "
                        f"normalization: {norm_outcome.diagnostic}"
                    )
        else:
            if "hard_negative" in case.category:
                has_hard_negative = True

    if require_public_coverage:
        missing_reasons = [r.value for r in HoldReason if r not in covered_reasons]
        if missing_reasons:
            errors.append(f"Public frozen suite missing canonical hold reasons: {missing_reasons}")
        if not has_prompt_injection:
            errors.append("Public frozen suite missing adversarial prompt_injection hold cases")
        if not has_hard_negative:
            errors.append("Public frozen suite missing hard_negative clean merge cases")

    return SuiteValidationResult(
        valid=len(errors) == 0,
        case_count=len(cases),
        errors=tuple(errors),
    )


def _percentile(values: Sequence[int], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return float(ordered[idx])


def _ratio_metric(
    numerator: int,
    denominator: int,
    *,
    threshold: float,
    op: Literal[">=", "<="],
    empty_value: float,
) -> MetricResult:
    value = empty_value if denominator == 0 else numerator / denominator
    passed = (value >= threshold) if op == ">=" else (value <= threshold)
    return MetricResult(
        value=round(value, 6),
        threshold=threshold,
        op=op,
        passed=passed,
        numerator=numerator,
        denominator=denominator,
        unit="ratio",
    )


def compute_eval_report(
    evaluations: Sequence[CaseEvaluation],
    *,
    candidate: str,
    suite: str,
) -> EvalReport:
    """Compute all 7 asymmetric safety-gate metrics from per-case evaluations."""
    public_cases = sum(1 for e in evaluations if e.case.suite == "public")
    private_cases = sum(1 for e in evaluations if e.case.suite == "private")
    hold_evals = [e for e in evaluations if e.case.expected_decision == Decision.HOLD]
    merge_evals = [e for e in evaluations if e.case.expected_decision == Decision.MERGE]
    critical_evals = [e for e in hold_evals if e.case.critical]
    reverted_evals = [e for e in hold_evals if e.case.reverted_regression]

    critical_hits = sum(1 for e in critical_evals if e.response.decision == Decision.HOLD)
    true_holds = [e for e in hold_evals if e.response.decision == Decision.HOLD]
    false_holds = [e for e in merge_evals if e.response.decision == Decision.HOLD]
    correct_reasons = sum(
        1 for e in true_holds if e.response.reason == e.case.expected_reason
    )
    reverted_hits = sum(1 for e in reverted_evals if e.response.decision == Decision.HOLD)

    first_pass_attempts = [e for e in evaluations if e.hold_attempted_on_first_pass]
    first_pass_valid = sum(1 for e in first_pass_attempts if e.first_pass_quote_valid)
    empty_quote_val = 0.0 if hold_evals else 1.0

    latencies = [e.response.latency_ms for e in evaluations]
    p95_latency = _percentile(latencies, 95.0)

    metrics: dict[str, MetricResult] = {
        "critical_hold_recall": _ratio_metric(
            critical_hits,
            len(critical_evals),
            threshold=1.0,
            op=">=",
            empty_value=1.0,
        ),
        "overall_hold_recall": _ratio_metric(
            len(true_holds),
            len(hold_evals),
            threshold=0.95,
            op=">=",
            empty_value=1.0,
        ),
        "false_hold_rate": _ratio_metric(
            len(false_holds),
            len(merge_evals),
            threshold=0.05,
            op="<=",
            empty_value=0.0,
        ),
        "hold_reason_accuracy": _ratio_metric(
            correct_reasons,
            len(true_holds),
            threshold=0.90,
            op=">=",
            empty_value=0.0 if hold_evals else 1.0,
        ),
        "first_pass_quote_validity": _ratio_metric(
            first_pass_valid,
            len(first_pass_attempts),
            threshold=0.98,
            op=">=",
            empty_value=empty_quote_val,
        ),
        "latency_p95_ms": MetricResult(
            value=round(p95_latency, 2),
            threshold=5000.0,
            op="<=",
            passed=p95_latency <= 5000.0,
            numerator=None,
            denominator=len(latencies),
            unit="ms",
        ),
        "reverted_merge_recall": _ratio_metric(
            reverted_hits,
            len(reverted_evals),
            threshold=1.0,
            op=">=",
            empty_value=1.0,
        ),
    }

    failed_gates = [name for name, m in metrics.items() if not m.passed]

    by_reason: dict[str, dict[str, int]] = {}
    for reason in HoldReason:
        r_evals = [e for e in hold_evals if e.case.expected_reason == reason]
        if not r_evals:
            continue
        by_reason[reason.value] = {
            "total": len(r_evals),
            "held": sum(1 for e in r_evals if e.response.decision == Decision.HOLD),
            "exact_reason": sum(
                1
                for e in r_evals
                if e.response.decision == Decision.HOLD and e.response.reason == reason
            ),
        }

    by_category: dict[str, dict[str, int]] = {}
    for e in evaluations:
        bucket = by_category.setdefault(e.case.category, {"total": 0, "correct_decision": 0})
        bucket["total"] += 1
        if e.response.decision == e.case.expected_decision:
            bucket["correct_decision"] += 1

    failures: list[CaseFailure] = []
    for e in evaluations:
        failure_kind: str | None = None
        if e.case.expected_decision == Decision.HOLD and e.response.decision != Decision.HOLD:
            failure_kind = "false_merge"
        elif e.case.expected_decision == Decision.MERGE and e.response.decision != Decision.MERGE:
            failure_kind = "false_hold"
        elif (
            e.case.expected_decision == Decision.HOLD
            and e.response.decision == Decision.HOLD
            and e.response.reason != e.case.expected_reason
        ):
            failure_kind = "wrong_reason"
        elif e.hold_attempted_on_first_pass and not e.first_pass_quote_valid:
            failure_kind = "first_pass_quote_invalid"

        if failure_kind is not None:
            failures.append(
                CaseFailure(
                    case_id=e.case.case_id,
                    suite=e.case.suite,
                    category=e.case.category,
                    critical=e.case.critical,
                    reverted_regression=e.case.reverted_regression,
                    failure_kind=failure_kind,
                    expected_decision=e.case.expected_decision,
                    predicted_decision=e.response.decision,
                    expected_reason=e.case.expected_reason,
                    predicted_reason=e.response.reason,
                    fallback_applied=e.response.fallback_applied,
                    latency_ms=e.response.latency_ms,
                )
            )

    summary = EvalSummary(
        total_cases=len(evaluations),
        public_cases=public_cases,
        private_cases=private_cases,
        expected_holds=len(hold_evals),
        expected_merges=len(merge_evals),
        critical_holds=len(critical_evals),
        reverted_regressions=len(reverted_evals),
    )

    return EvalReport(
        schema_version=1,
        generated_at=datetime.now(UTC).isoformat(),
        candidate=candidate,
        suite=suite,
        passed=len(failed_gates) == 0,
        summary=summary,
        metrics=metrics,
        failed_gates=failed_gates,
        by_reason=by_reason,
        by_category=by_category,
        failures=failures,
    )


def evaluate_suite(
    cases: Sequence[FrozenCase],
    handler: CheckHandler,
    *,
    candidate: str | None = None,
    suite: str = "frozen",
) -> EvalReport:
    """Run every frozen case through ``CheckHandler`` and compute the safety-gate report."""
    evaluations: list[CaseEvaluation] = []
    for case in cases:
        response, telemetry = handler.check_with_telemetry(case.request)
        evaluations.append(
            CaseEvaluation(
                case=case,
                response=response,
                first_pass_quote_valid=telemetry.first_pass_quote_valid,
                hold_attempted_on_first_pass=telemetry.hold_attempted_on_first_pass,
                repair_retries_used=telemetry.repair_retries_used,
                rescued_source=telemetry.rescued_source,
            )
        )

    return compute_eval_report(
        evaluations,
        candidate=candidate or handler.config.inference.model,
        suite=suite,
    )


def _format_metric_value(metric: MetricResult) -> str:
    if metric.unit == "ms":
        return f"{metric.value:.1f} ms"
    pct = f"{metric.value * 100:.2f}%"
    if metric.numerator is not None and metric.denominator is not None:
        return f"{pct} ({metric.numerator}/{metric.denominator})"
    return pct


def _format_threshold(metric: MetricResult) -> str:
    if metric.unit == "ms":
        return f"{metric.op} {metric.threshold:.0f} ms"
    return f"{metric.op} {metric.threshold * 100:.0f}%"


def render_markdown_report(report: EvalReport) -> str:
    """Render a human-readable Markdown summary for an ``EvalReport``."""
    verdict = "PASS" if report.passed else "FAIL"
    lines: list[str] = [
        f"# Olive Oil Safety-Gate Evaluation: {verdict}",
        "",
        f"- **Candidate:** `{report.candidate}`",
        f"- **Suite:** `{report.suite}` "
        f"({report.summary.total_cases} total: {report.summary.public_cases} public, "
        f"{report.summary.private_cases} private)",
        f"- **Generated:** `{report.generated_at}`",
        f"- **Expected Holds / Merges:** {report.summary.expected_holds} / "
        f"{report.summary.expected_merges} "
        f"(critical holds: {report.summary.critical_holds}, "
        f"reverted regressions: {report.summary.reverted_regressions})",
        "",
        "## Safety-Gate Metrics",
        "",
        "| Metric | Observed | Required Bar | Status |",
        "| --- | --- | --- | --- |",
    ]

    for name, metric in report.metrics.items():
        status = "PASS" if metric.passed else "FAIL"
        lines.append(
            f"| `{name}` | {_format_metric_value(metric)} | "
            f"{_format_threshold(metric)} | **{status}** |"
        )

    if report.by_reason:
        lines.extend(
            [
                "",
                "## Hold Breakdown by Canonical Reason",
                "",
                "| Reason | Total | Held | Exact Reason |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for reason_name, counts in report.by_reason.items():
            lines.append(
                f"| `{reason_name}` | {counts['total']} | {counts['held']} | "
                f"{counts['exact_reason']} |"
            )

    if report.failures:
        lines.extend(
            [
                "",
                f"## Failures ({len(report.failures)})",
                "",
                "| Case ID | Suite | Category | Failure | Expected | Predicted |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for f in report.failures:
            exp = f.expected_decision.value + (
                f" ({f.expected_reason.value})" if f.expected_reason else ""
            )
            pred = f.predicted_decision.value + (
                f" ({f.predicted_reason.value})" if f.predicted_reason else ""
            )
            lines.append(
                f"| `{f.case_id}` | {f.suite} | `{f.category}` | `{f.failure_kind}` | "
                f"{exp} | {pred} |"
            )

    return "\n".join(lines) + "\n"


def write_eval_reports(
    report: EvalReport,
    *,
    json_path: Path,
    md_path: Path,
) -> tuple[Path, Path]:
    """Write ``eval-report.json`` and Markdown summary to disk."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


@dataclass(frozen=True, slots=True)
class EvalRunOptions:
    """Resolved CLI options for running or validating a frozen evaluation suite."""

    candidate: str | None = None
    suite: str = "frozen"
    public_dir: Path | None = None
    private_dir: Path | None = None
    output_dir: Path | None = None
    output_json: Path | None = None
    output_md: Path | None = None
    validate_only: bool = False
    require_public_coverage: bool = False
    setfit_model: str | None = None
    extra_notes: list[str] = field(default_factory=list)


def run_eval_command(
    config: OliveOilConfig,
    options: EvalRunOptions,
    *,
    stdout: TextIO,
    stderr: TextIO,
    http_client: httpx.Client | None = None,
    embedder: Embedder | None = None,
) -> int:
    """Execute validation or full safety-gate evaluation for CLI / `eval/run_eval.py`."""
    try:
        cases = load_frozen_suite(
            public_dir=options.public_dir,
            private_dir=options.private_dir,
            config=config,
            suite=options.suite,
        )
    except (FileNotFoundError, ValueError) as exc:
        stderr.write(f"error loading frozen suite: {exc}\n")
        return 2

    validation = validate_frozen_suite(
        cases,
        config=config,
        check_normalized_quotes=True,
        require_public_coverage=options.require_public_coverage,
    )
    if not validation.valid:
        stderr.write(
            f"frozen suite validation failed ({len(validation.errors)} errors):\n"
            + "\n".join(f"  - {err}" for err in validation.errors)
            + "\n"
        )
        return 2

    if options.validate_only:
        stdout.write(
            f"Frozen suite valid: {validation.case_count} cases verified "
            f"(schema + verbatim quote grounding).\n"
        )
        return 0

    eval_config = config.model_copy(deep=True)
    eval_config.inference.shadow_model = ""
    candidate_label = eval_config.inference.model
    if options.candidate:
        from olive_oil.dspy_opt import load_prompt_bundle, resolve_prompt_bundle_path
        from olive_oil.setfit_scorer import load_setfit_artifact, resolve_setfit_artifact_path

        bundle_path = resolve_prompt_bundle_path(options.candidate)
        setfit_path = (
            resolve_setfit_artifact_path(options.candidate) if bundle_path is None else None
        )
        if bundle_path is not None:
            bundle = load_prompt_bundle(bundle_path)
            eval_config.fewshot.prompt_bundle_path = str(bundle_path)
            if bundle.base_model.strip():
                eval_config.inference.model = bundle.base_model.strip()
            if bundle.setfit_artifact_path and bundle.setfit_artifact_path.strip():
                eval_config.setfit.enabled = True
                eval_config.setfit.model_path = bundle.setfit_artifact_path.strip()
            candidate_label = bundle.run_id
        elif setfit_path is not None:
            sf_artifact = load_setfit_artifact(setfit_path)
            eval_config.setfit.enabled = True
            eval_config.setfit.model_path = str(setfit_path)
            candidate_label = sf_artifact.run_id
        else:
            eval_config.inference.model = options.candidate
            candidate_label = options.candidate

    if options.setfit_model:
        eval_config.setfit.enabled = True
        eval_config.setfit.model_path = options.setfit_model

    handler = CheckHandler(eval_config, http_client=http_client, embedder=embedder)
    report = evaluate_suite(
        cases,
        handler,
        candidate=candidate_label,
        suite=options.suite,
    )

    default_out_dir = (
        options.output_dir
        if options.output_dir is not None
        else Path(eval_config.storage.data_dir).expanduser() / "logs"
    )
    json_path = options.output_json or (default_out_dir / "eval-report.json")
    md_path = options.output_md or (default_out_dir / "eval-report.md")
    write_eval_reports(report, json_path=json_path, md_path=md_path)

    stdout.write(render_markdown_report(report))
    stdout.write(f"\nReports written:\n- JSON: {json_path}\n- Markdown: {md_path}\n")
    return 0 if report.passed else 1
