"""CLI for Olive Oil (`check`, `serve`, `eval`, `benchmark`, `doctor`, `shadow-report`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

from olive_oil.benchmark import (
    BenchmarkOptions,
    parse_candidate_args,
    run_benchmark_command,
)
from olive_oil.config import load_config
from olive_oil.doctor import format_doctor_report, run_doctor
from olive_oil.eval_suite import EvalRunOptions, run_eval_command
from olive_oil.judge import CheckHandler, JudgeError
from olive_oil.schema import CheckRequest
from olive_oil.server import serve
from olive_oil.shadow import (
    format_shadow_report,
    load_shadow_records,
    shadow_log_path,
    summarize_shadow_records,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="olive-oil",
        description="Local semantic merge-check classifier service.",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to olive-oil.toml (overrides OLIVE_OIL_CONFIG and default config path).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_parser = subparsers.add_parser(
        "check",
        help="Read a v1 merge-check JSON request from stdin and write the verdict JSON to stdout.",
    )
    check_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the local HTTP sidecar (GET /v1/health, POST /v1/check).",
    )
    serve_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    serve_parser.add_argument(
        "--host",
        default=None,
        help="Bind host (default: from config, 127.0.0.1).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Bind port (default: from config, 8787).",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Evaluate a candidate model against the immutable frozen validation suite.",
    )
    eval_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    eval_parser.add_argument(
        "--candidate",
        default=None,
        help="Candidate model tag/ref (overrides inference.model in config).",
    )
    eval_parser.add_argument(
        "--suite",
        default="frozen",
        help="Suite to evaluate: 'frozen' (public + private), 'public', 'private', or dir path.",
    )
    eval_parser.add_argument(
        "--public-dir",
        type=Path,
        default=None,
        help="Override public frozen validation suite directory.",
    )
    eval_parser.add_argument(
        "--private-dir",
        type=Path,
        default=None,
        help="Override private frozen regression directory.",
    )
    eval_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for eval-report.json and eval-report.md (default: <data_dir>/logs).",
    )
    eval_parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Explicit output path for eval-report.json.",
    )
    eval_parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Explicit output path for Markdown report.",
    )
    eval_parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate suite schemas and quote grounding without calling the model.",
    )
    eval_parser.add_argument(
        "--require-public-coverage",
        action="store_true",
        help="Require all 5 canonical hold reasons, prompt-injection holds, and hard negatives.",
    )

    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help=(
            "Benchmark configured candidate Ollama models via `olive-oil eval` "
            "and select the Day-1 default winner."
        ),
    )
    benchmark_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    benchmark_parser.add_argument(
        "--candidates",
        default=None,
        help=(
            "Comma-separated list of candidate model tags "
            "(defaults to [benchmark].candidates / the 5 Day-1 candidates)."
        ),
    )
    benchmark_parser.add_argument(
        "--candidate",
        dest="repeated_candidates",
        action="append",
        default=None,
        help="Candidate model tag to include (may be passed multiple times).",
    )
    benchmark_parser.add_argument(
        "--suite",
        default="frozen",
        help="Suite to evaluate: 'frozen' (public + private), 'public', 'private', or dir path.",
    )
    benchmark_parser.add_argument(
        "--public-dir",
        type=Path,
        default=None,
        help="Override public frozen validation suite directory.",
    )
    benchmark_parser.add_argument(
        "--private-dir",
        type=Path,
        default=None,
        help="Override private frozen regression directory.",
    )
    benchmark_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Directory for benchmark-report.json, benchmark-report.md, and per-candidate reports "
            "(default: <data_dir>/logs/benchmark)."
        ),
    )
    benchmark_parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Explicit output path for benchmark-report.json.",
    )
    benchmark_parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Explicit output path for Markdown comparison report.",
    )
    benchmark_parser.add_argument(
        "--update-config",
        type=Path,
        default=None,
        help=(
            "Path to olive-oil.toml (or olive-oil.example.toml) to update [inference].model "
            "when a candidate passes the Day-1 exit bar."
        ),
    )
    benchmark_parser.add_argument(
        "--skip-availability-check",
        action="store_true",
        help="Skip Ollama /api/tags availability pre-check and evaluate every candidate directly.",
    )

    doctor_parser = subparsers.add_parser(
        "doctor",
        help=(
            "Check Ollama reachability, config validity, data_dir free space, "
            "and cloud credentials."
        ),
    )
    doctor_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    doctor_parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit diagnostics as machine-readable JSON.",
    )

    shadow_report_parser = subparsers.add_parser(
        "shadow-report",
        help="Summarize shadow-mode agreement rate, disagreements, and latency deltas.",
    )
    shadow_report_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    shadow_report_parser.add_argument(
        "--log",
        dest="log_path",
        default=None,
        help="Path to shadow.jsonl (default: <storage.data_dir>/logs/shadow.jsonl).",
    )
    shadow_report_parser.add_argument(
        "--model",
        dest="shadow_model",
        default=None,
        help="Filter report to a specific shadow model name.",
    )
    shadow_report_parser.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    shadow_report_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum disagreement and error cases shown in text output (default: 20).",
    )

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Entry point for the `olive-oil` CLI."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    config_path = args.sub_config_path or args.config_path

    if args.command == "doctor":
        report = run_doctor(config_path=config_path)
        if args.json_output:
            out_stream.write(report.model_dump_json(indent=2) + "\n")
        else:
            out_stream.write(format_doctor_report(report))
        return 0 if report.ok else 1

    try:
        config = load_config(config_path)
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        err_stream.write(f"error loading config: {exc}\n")
        return 2

    if args.command == "check":
        raw_input = in_stream.read()
        try:
            request = CheckRequest.model_validate_json(raw_input)
        except ValidationError as exc:
            err_stream.write(f"invalid request: {exc}\n")
            return 2

        handler = CheckHandler(config)
        try:
            response = handler.check(request)
        except JudgeError as exc:
            err_stream.write(
                json.dumps({"error": exc.error_code, "message": str(exc)}) + "\n"
            )
            return 1
        except ValidationError as exc:
            err_stream.write(f"merge-check failed: {exc}\n")
            return 1

        out_stream.write(response.model_dump_json() + "\n")
        out_stream.flush()
        handler.wait_for_shadow(timeout=config.inference.timeout_secs + 5.0)
        return 0

    if args.command == "serve":
        serve(config, host=args.host, port=args.port)
        return 0

    if args.command == "eval":
        options = EvalRunOptions(
            candidate=args.candidate,
            suite=args.suite,
            public_dir=args.public_dir,
            private_dir=args.private_dir,
            output_dir=args.output_dir,
            output_json=args.output_json,
            output_md=args.output_md,
            validate_only=args.validate_only,
            require_public_coverage=args.require_public_coverage,
        )
        return run_eval_command(config, options, stdout=out_stream, stderr=err_stream)

    if args.command == "benchmark":
        bench_options = BenchmarkOptions(
            candidates=parse_candidate_args(args.candidates, args.repeated_candidates),
            suite=args.suite,
            public_dir=args.public_dir,
            private_dir=args.private_dir,
            output_dir=args.output_dir,
            output_json=args.output_json,
            output_md=args.output_md,
            update_config=args.update_config,
            skip_availability_check=args.skip_availability_check,
        )
        return run_benchmark_command(config, bench_options, stdout=out_stream, stderr=err_stream)

    if args.command == "shadow-report":
        resolved_log = Path(args.log_path) if args.log_path else shadow_log_path(config)
        try:
            records = load_shadow_records(resolved_log, shadow_model=args.shadow_model)
        except ValueError as exc:
            err_stream.write(f"error reading shadow log: {exc}\n")
            return 2

        shadow_summary = summarize_shadow_records(records, log_path=resolved_log)
        if args.output_format == "json":
            out_stream.write(shadow_summary.model_dump_json(indent=2) + "\n")
        else:
            out_stream.write(format_shadow_report(shadow_summary, limit=args.limit))
        return 0

    err_stream.write(f"unknown command: {args.command}\n")
    return 2


def entrypoint() -> None:
    """Console script wrapper exiting with the integer status from main()."""
    raise SystemExit(main())
