"""Multi-model Day-1 pre-trained judge benchmark runner and winner selection."""

from __future__ import annotations

import io
import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

import httpx
from pydantic import BaseModel, ConfigDict, Field

from olive_oil.config import DAY1_CANDIDATE_MODELS, OliveOilConfig
from olive_oil.eval_suite import (
    EvalReport,
    EvalRunOptions,
    MetricResult,
    load_frozen_suite,
    run_eval_command,
    validate_frozen_suite,
)

__all__ = [
    "DAY1_CANDIDATE_MODELS",
    "DAY1_CRITICAL_RECALL_MIN",
    "DAY1_FALSE_HOLD_RATE_MAX",
    "METRIC_ORDER",
    "BenchmarkOptions",
    "BenchmarkReport",
    "BenchmarkSelection",
    "CandidateBenchmarkResult",
    "parse_candidate_args",
    "rank_and_select_candidates",
    "render_benchmark_markdown",
    "run_benchmark",
    "run_benchmark_command",
    "update_config_default_model",
    "write_benchmark_reports",
]

DAY1_CRITICAL_RECALL_MIN = 1.0
DAY1_FALSE_HOLD_RATE_MAX = 0.05

METRIC_ORDER: tuple[str, ...] = (
    "critical_hold_recall",
    "overall_hold_recall",
    "false_hold_rate",
    "hold_reason_accuracy",
    "first_pass_quote_validity",
    "reverted_merge_recall",
    "latency_p95_ms",
)

_TABLE_HEADER_RE = re.compile(r"^\s*\[([^\[\]]+)\]\s*(?:#.*)?$")
_MODEL_ASSIGN_RE = re.compile(
    r'^(?P<prefix>\s*model\s*=\s*)(?P<value>"(?:[^"\\]|\\.)*"|\'[^\']*\')(?P<suffix>\s*(?:#.*)?)$'
)
_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


class CandidateBenchmarkResult(BaseModel):
    """Evaluation outcome for a single candidate model in a benchmark run."""

    model_config = ConfigDict(extra="forbid")

    model: str
    status: Literal["evaluated", "missing", "error"]
    eval_exit_code: int | None = None
    passed_full_gate: bool = False
    passed_day1_bar: bool = False
    rank: int | None = None
    metrics: dict[str, MetricResult] = Field(default_factory=dict)
    failed_gates: list[str] = Field(default_factory=list)
    report_json_path: str | None = None
    report_md_path: str | None = None
    error: str | None = None


class BenchmarkSelection(BaseModel):
    """Winning model selection summary from a multi-model benchmark run."""

    model_config = ConfigDict(extra="forbid")

    winner: str | None = None
    passed_day1_bar: bool = False
    passed_full_gate: bool = False
    reason: str
    criteria: dict[str, Any] = Field(
        default_factory=lambda: {
            "critical_hold_recall_min": DAY1_CRITICAL_RECALL_MIN,
            "false_hold_rate_max": DAY1_FALSE_HOLD_RATE_MAX,
            "tie_breakers": [
                "passed_full_gate (desc)",
                "critical_hold_recall (desc)",
                "overall_hold_recall (desc)",
                "hold_reason_accuracy (desc)",
                "false_hold_rate (asc)",
                "first_pass_quote_validity (desc)",
                "latency_p95_ms (asc)",
            ],
        }
    )


class BenchmarkReport(BaseModel):
    """Machine-readable multi-model comparison report (`benchmark-report.json`)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    generated_at: str
    suite: str
    total_cases: int
    backend: str
    base_url: str
    candidates_requested: list[str]
    installed_models: list[str] | None = None
    results: list[CandidateBenchmarkResult]
    selection: BenchmarkSelection
    config_updated: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkOptions:
    """Resolved options for running a multi-model Day-1 benchmark."""

    candidates: Sequence[str] | None = None
    suite: str = "frozen"
    public_dir: Path | None = None
    private_dir: Path | None = None
    output_dir: Path | None = None
    output_json: Path | None = None
    output_md: Path | None = None
    update_config: Path | None = None
    skip_availability_check: bool = False


def _metric_val(
    result: CandidateBenchmarkResult,
    name: str,
    *,
    default: float,
) -> float:
    metric = result.metrics.get(name)
    return metric.value if metric is not None else default


def _ranking_key(
    indexed: tuple[int, CandidateBenchmarkResult],
) -> tuple[int, int, float, float, float, float, float, float, int]:
    idx, res = indexed
    return (
        0 if res.passed_day1_bar else 1,
        0 if res.passed_full_gate else 1,
        -_metric_val(res, "critical_hold_recall", default=0.0),
        -_metric_val(res, "overall_hold_recall", default=0.0),
        -_metric_val(res, "hold_reason_accuracy", default=0.0),
        _metric_val(res, "false_hold_rate", default=1.0),
        -_metric_val(res, "first_pass_quote_validity", default=0.0),
        _metric_val(res, "latency_p95_ms", default=float("inf")),
        idx,
    )


def rank_and_select_candidates(
    results: Sequence[CandidateBenchmarkResult],
) -> tuple[list[CandidateBenchmarkResult], BenchmarkSelection]:
    """Rank evaluated candidates and select the highest-ranked Day-1 winner.

    Evaluated candidates are ordered first by Day-1 exit bar compliance
    (``critical_hold_recall >= 1.0`` and ``false_hold_rate <= 0.05``), then full
    7-metric safety-gate compliance, then overall recall, hold reason accuracy,
    false-hold rate, first-pass quote validity, and p95 latency.
    Non-evaluated candidates (``missing`` or ``error``) appear after evaluated
    ones in their original order with ``rank=None``.
    """
    evaluated = [
        (idx, res) for idx, res in enumerate(results) if res.status == "evaluated"
    ]
    non_evaluated = [
        res.model_copy(update={"rank": None})
        for res in results
        if res.status != "evaluated"
    ]

    evaluated_sorted = sorted(evaluated, key=_ranking_key)
    ranked_evaluated = [
        res.model_copy(update={"rank": pos})
        for pos, (_idx, res) in enumerate(evaluated_sorted, start=1)
    ]
    ordered = [*ranked_evaluated, *non_evaluated]

    eligible = [res for res in ranked_evaluated if res.passed_day1_bar]
    if eligible:
        winner = eligible[0]
        crit = _metric_val(winner, "critical_hold_recall", default=0.0) * 100.0
        fh = _metric_val(winner, "false_hold_rate", default=1.0) * 100.0
        overall = _metric_val(winner, "overall_hold_recall", default=0.0) * 100.0
        reason_acc = _metric_val(winner, "hold_reason_accuracy", default=0.0) * 100.0
        p95 = _metric_val(winner, "latency_p95_ms", default=0.0)
        gate_note = (
            "passed all 7 safety-gate metrics"
            if winner.passed_full_gate
            else f"passed Day-1 exit bar (failed secondary gates: {', '.join(winner.failed_gates)})"
        )
        selection = BenchmarkSelection(
            winner=winner.model,
            passed_day1_bar=True,
            passed_full_gate=winner.passed_full_gate,
            reason=(
                f"Selected '{winner.model}': {gate_note} "
                f"(critical_hold_recall={crit:.1f}%, false_hold_rate={fh:.2f}%, "
                f"overall_hold_recall={overall:.1f}%, hold_reason_accuracy={reason_acc:.1f}%, "
                f"latency_p95={p95:.1f}ms)."
            ),
        )
    else:
        evaluated_count = len(ranked_evaluated)
        missing_count = sum(1 for r in non_evaluated if r.status == "missing")
        error_count = sum(1 for r in non_evaluated if r.status == "error")
        selection = BenchmarkSelection(
            winner=None,
            passed_day1_bar=False,
            passed_full_gate=False,
            reason=(
                "No candidate met the Day-1 exit bar "
                "(critical_hold_recall >= 100% and false_hold_rate <= 5%): "
                f"{evaluated_count} evaluated, {missing_count} missing, {error_count} error."
            ),
        )

    return ordered, selection


def update_config_default_model(config_path: Path, model: str) -> Path:
    """Update ``[inference].model`` in a TOML config file while preserving comments/formatting."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    original_text = config_path.read_text(encoding="utf-8")
    tomllib.loads(original_text)

    lines = original_text.splitlines(keepends=True)
    in_inference = False
    inference_header_idx: int | None = None
    replaced = False

    quoted_model = json.dumps(model)

    for idx, line in enumerate(lines):
        stripped_eol = line.rstrip("\r\n")
        eol = line[len(stripped_eol) :]

        header_match = _TABLE_HEADER_RE.match(stripped_eol)
        if header_match is not None:
            section_name = header_match.group(1).strip()
            in_inference = section_name == "inference"
            if in_inference and inference_header_idx is None:
                inference_header_idx = idx
            continue

        if in_inference:
            model_match = _MODEL_ASSIGN_RE.match(stripped_eol)
            if model_match is not None:
                lines[idx] = (
                    f"{model_match.group('prefix')}{quoted_model}{model_match.group('suffix')}{eol}"
                )
                replaced = True
                break

    if not replaced:
        if inference_header_idx is not None:
            insert_line = f"model = {quoted_model}\n"
            lines.insert(inference_header_idx + 1, insert_line)
        else:
            if lines and not lines[-1].endswith("\n"):
                lines[-1] = lines[-1] + "\n"
            if lines and lines[-1].strip():
                lines.append("\n")
            lines.append("[inference]\n")
            lines.append(f"model = {quoted_model}\n")

    updated_text = "".join(lines)
    parsed = tomllib.loads(updated_text)
    OliveOilConfig.model_validate(parsed)
    config_path.write_text(updated_text, encoding="utf-8")
    return config_path


def _model_is_installed(candidate: str, installed_models: Sequence[str]) -> bool:
    if candidate in installed_models:
        return True
    return ":" not in candidate and f"{candidate}:latest" in installed_models


def _query_ollama_installed_models(
    config: OliveOilConfig,
    *,
    http_client: httpx.Client | None = None,
) -> tuple[list[str] | None, str | None]:
    """Query Ollama ``/api/tags`` to discover locally installed models.

    Returns ``(installed_models, connection_error)``.
    - ``([names...], None)`` when Ollama returned ``/api/tags``
    - ``(None, None)`` when endpoint returned 404/405/501 (not exposed by backend/mock)
    - ``(None, "error message")`` when Ollama is unreachable or returned a transport/5xx error
    """
    tags_url = f"{config.inference.base_url.rstrip('/')}/api/tags"
    timeout = min(float(config.inference.timeout_secs), 5.0)
    try:
        if http_client is not None:
            resp = http_client.get(tags_url, timeout=timeout)
        else:
            with httpx.Client(timeout=timeout) as client:
                resp = client.get(tags_url)
    except httpx.HTTPError as exc:
        return None, f"Ollama unreachable at {tags_url}: {exc}"

    if resp.status_code in {404, 405, 501}:
        return None, None

    try:
        resp.raise_for_status()
        payload = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        return None, f"Failed to query Ollama tags at {tags_url}: {exc}"

    raw_models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(raw_models, list):
        return [], None

    names = [
        str(entry["name"])
        for entry in raw_models
        if isinstance(entry, dict) and "name" in entry
    ]
    return names, None


def _model_slug(model: str) -> str:
    slug = _SLUG_RE.sub("_", model).strip("._-")
    return slug or "candidate"


def parse_candidate_args(
    candidates_csv: str | None = None,
    repeated_candidates: Sequence[str] | None = None,
) -> list[str] | None:
    """Parse CLI ``--candidates`` (comma-separated) and repeated ``--candidate`` flags."""
    if candidates_csv is None and not repeated_candidates:
        return None
    items: list[str] = []
    if candidates_csv is not None:
        items.extend(part.strip() for part in candidates_csv.split(",") if part.strip())
    if repeated_candidates:
        items.extend(part.strip() for part in repeated_candidates if part.strip())
    return items


def _resolve_candidates(
    config: OliveOilConfig,
    requested: Sequence[str] | None,
) -> list[str]:
    source = list(requested) if requested is not None else list(config.benchmark.candidates)
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in source:
        name = raw.strip()
        if name and name not in seen:
            seen.add(name)
            cleaned.append(name)
    if not cleaned:
        raise ValueError("Benchmark candidate list is empty")
    return cleaned


def run_benchmark(
    config: OliveOilConfig,
    options: BenchmarkOptions,
    *,
    http_client: httpx.Client | None = None,
) -> BenchmarkReport:
    """Evaluate configured candidate models via ``olive-oil eval`` and select a Day-1 winner."""
    candidates = _resolve_candidates(config, options.candidates)

    # Validate the frozen suite once up front before invoking any model.
    cases = load_frozen_suite(
        public_dir=options.public_dir,
        private_dir=options.private_dir,
        config=config,
        suite=options.suite,
    )
    validation = validate_frozen_suite(cases, config=config, check_normalized_quotes=True)
    if not validation.valid:
        joined = "; ".join(validation.errors)
        raise ValueError(f"Frozen suite validation failed: {joined}")

    default_out_dir = (
        options.output_dir
        if options.output_dir is not None
        else Path(config.storage.data_dir).expanduser() / "logs" / "benchmark"
    )
    candidates_dir = default_out_dir / "candidates"

    installed_models: list[str] | None = None
    backend_error: str | None = None
    if config.inference.backend == "ollama" and not options.skip_availability_check:
        installed_models, backend_error = _query_ollama_installed_models(
            config,
            http_client=http_client,
        )

    raw_results: list[CandidateBenchmarkResult] = []
    for candidate in candidates:
        if backend_error is not None:
            raw_results.append(
                CandidateBenchmarkResult(
                    model=candidate,
                    status="error",
                    error=backend_error,
                )
            )
            continue

        if installed_models is not None and not _model_is_installed(candidate, installed_models):
            raw_results.append(
                CandidateBenchmarkResult(
                    model=candidate,
                    status="missing",
                    error=(
                        f"Model '{candidate}' is not installed in Ollama "
                        f"(run `ollama pull {candidate}` or import its GGUF Modelfile)."
                    ),
                )
            )
            continue

        cand_dir = candidates_dir / _model_slug(candidate)
        cand_json = cand_dir / "eval-report.json"
        cand_md = cand_dir / "eval-report.md"
        eval_options = EvalRunOptions(
            candidate=candidate,
            suite=options.suite,
            public_dir=options.public_dir,
            private_dir=options.private_dir,
            output_dir=cand_dir,
            output_json=cand_json,
            output_md=cand_md,
        )
        eval_stdout = io.StringIO()
        eval_stderr = io.StringIO()
        try:
            exit_code = run_eval_command(
                config,
                eval_options,
                stdout=eval_stdout,
                stderr=eval_stderr,
            )
        except Exception as exc:
            raw_results.append(
                CandidateBenchmarkResult(
                    model=candidate,
                    status="error",
                    error=f"Evaluation failed: {exc}",
                )
            )
            continue

        if exit_code not in {0, 1} or not cand_json.is_file():
            err_detail = eval_stderr.getvalue().strip() or f"olive-oil eval exited {exit_code}"
            raw_results.append(
                CandidateBenchmarkResult(
                    model=candidate,
                    status="error",
                    eval_exit_code=exit_code,
                    error=err_detail,
                )
            )
            continue

        eval_report = EvalReport.model_validate_json(cand_json.read_text(encoding="utf-8"))
        crit_recall = eval_report.metrics["critical_hold_recall"].value
        false_hold_rate = eval_report.metrics["false_hold_rate"].value
        passed_day1 = (
            crit_recall >= DAY1_CRITICAL_RECALL_MIN
            and false_hold_rate <= DAY1_FALSE_HOLD_RATE_MAX
        )

        raw_results.append(
            CandidateBenchmarkResult(
                model=candidate,
                status="evaluated",
                eval_exit_code=exit_code,
                passed_full_gate=eval_report.passed,
                passed_day1_bar=passed_day1,
                metrics=eval_report.metrics,
                failed_gates=eval_report.failed_gates,
                report_json_path=str(cand_json),
                report_md_path=str(cand_md),
            )
        )

    ranked_results, selection = rank_and_select_candidates(raw_results)

    updated_config_str: str | None = None
    if options.update_config is not None and selection.winner is not None:
        update_config_default_model(options.update_config, selection.winner)
        updated_config_str = str(options.update_config)

    return BenchmarkReport(
        schema_version=1,
        generated_at=datetime.now(UTC).isoformat(),
        suite=options.suite,
        total_cases=len(cases),
        backend=config.inference.backend,
        base_url=config.inference.base_url,
        candidates_requested=candidates,
        installed_models=installed_models,
        results=ranked_results,
        selection=selection,
        config_updated=updated_config_str,
    )


def _fmt_cell(result: CandidateBenchmarkResult, metric_name: str) -> str:
    if result.status != "evaluated":
        return "—"
    metric = result.metrics.get(metric_name)
    if metric is None:
        return "—"
    if metric.unit == "ms":
        return f"{metric.value:.1f} ms"
    return f"{metric.value * 100:.2f}%"


def render_benchmark_markdown(report: BenchmarkReport) -> str:
    """Render a side-by-side Markdown comparison report for a ``BenchmarkReport``."""
    winner_label = f"`{report.selection.winner}`" if report.selection.winner else "**None**"
    lines: list[str] = [
        "# Olive Oil Day-1 Pre-Trained Judge Benchmark",
        "",
        f"- **Generated:** `{report.generated_at}`",
        f"- **Suite:** `{report.suite}` ({report.total_cases} frozen validation cases)",
        f"- **Backend:** `{report.backend}` (`{report.base_url}`)",
        "- **Day-1 Exit Bar:** `critical_hold_recall >= 100%` and `false_hold_rate <= 5%`",
        f"- **Selected Default Winner:** {winner_label}",
        f"- **Selection Rationale:** {report.selection.reason}",
    ]
    if report.config_updated:
        lines.append(f"- **Config Updated:** `{report.config_updated}`")

    lines.extend(
        [
            "",
            "## Side-by-Side Safety-Gate Comparison",
            "",
            "| Rank | Model | Status | Day-1 Bar | Full Gate | Critical Recall | Overall Recall | "
            "False-Hold Rate | Reason Accuracy | 1st-Pass Quote | Reverted Recall | p95 Latency |",
            "| ---: | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for res in report.results:
        rank_str = str(res.rank) if res.rank is not None else "—"
        if res.status == "evaluated":
            day1_str = "**PASS**" if res.passed_day1_bar else "FAIL"
            full_str = "**PASS**" if res.passed_full_gate else "FAIL"
        else:
            day1_str = "—"
            full_str = "—"

        lines.append(
            f"| {rank_str} | `{res.model}` | `{res.status}` | {day1_str} | {full_str} | "
            f"{_fmt_cell(res, 'critical_hold_recall')} | "
            f"{_fmt_cell(res, 'overall_hold_recall')} | "
            f"{_fmt_cell(res, 'false_hold_rate')} | "
            f"{_fmt_cell(res, 'hold_reason_accuracy')} | "
            f"{_fmt_cell(res, 'first_pass_quote_validity')} | "
            f"{_fmt_cell(res, 'reverted_merge_recall')} | "
            f"{_fmt_cell(res, 'latency_p95_ms')} |"
        )

    skipped_or_failed = [r for r in report.results if r.status != "evaluated"]
    if skipped_or_failed:
        lines.extend(["", "## Missing or Errored Candidates", ""])
        for res in skipped_or_failed:
            lines.append(f"- **`{res.model}`** (`{res.status}`): {res.error or 'no details'}")

    failed_evaluated = [r for r in report.results if r.status == "evaluated" and r.failed_gates]
    if failed_evaluated:
        lines.extend(["", "## Failed Safety Gates by Candidate", ""])
        for res in failed_evaluated:
            gates = ", ".join(f"`{g}`" for g in res.failed_gates)
            lines.append(f"- **`{res.model}`**: {gates}")

    candidates_arg = ",".join(report.candidates_requested)
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "```bash",
            f"olive-oil benchmark --suite {report.suite} --candidates {candidates_arg}",
            "```",
        ]
    )

    return "\n".join(lines) + "\n"


def write_benchmark_reports(
    report: BenchmarkReport,
    *,
    json_path: Path,
    md_path: Path,
) -> tuple[Path, Path]:
    """Write combined ``benchmark-report.json`` and Markdown comparison table to disk."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_benchmark_markdown(report), encoding="utf-8")
    return json_path, md_path


def run_benchmark_command(
    config: OliveOilConfig,
    options: BenchmarkOptions,
    *,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    """Execute the multi-model benchmark CLI command and write Markdown + JSON reports."""
    try:
        report = run_benchmark(config, options)
    except (FileNotFoundError, ValueError) as exc:
        stderr.write(f"benchmark error: {exc}\n")
        return 2

    default_out_dir = (
        options.output_dir
        if options.output_dir is not None
        else Path(config.storage.data_dir).expanduser() / "logs" / "benchmark"
    )
    json_path = options.output_json or (default_out_dir / "benchmark-report.json")
    md_path = options.output_md or (default_out_dir / "benchmark-report.md")
    write_benchmark_reports(report, json_path=json_path, md_path=md_path)

    stdout.write(render_benchmark_markdown(report))
    stdout.write(f"\nBenchmark reports written:\n- JSON: {json_path}\n- Markdown: {md_path}\n")
    return 0 if report.selection.passed_day1_bar else 1
