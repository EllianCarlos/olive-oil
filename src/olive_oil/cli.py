"""Command-line interface for Olive Oil.

Subcommands: `check`, `serve`, `eval`, `benchmark`, `ingest`, `replay`, `doctor`, `shadow-report`,
`smoke-train`, `scheduled-train`, `publish`.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TextIO, cast

from pydantic import ValidationError

from olive_oil.adapters import (
    FeedbackRecord,
    JsonlFeedbackAdapter,
    PizzaDeliveryAdapter,
    load_replay_requests_from_jsonl,
)
from olive_oil.benchmark import (
    BenchmarkOptions,
    parse_candidate_args,
    run_benchmark_command,
)
from olive_oil.cloud_runner import CloudRunnerError
from olive_oil.config import load_config
from olive_oil.doctor import format_doctor_report, run_doctor
from olive_oil.dspy_opt import MissingDSPyDependencyError
from olive_oil.eval_suite import EvalRunOptions, run_eval_command
from olive_oil.judge import CheckHandler, JudgeError
from olive_oil.leakage import FrozenLeakageError
from olive_oil.lora_trainer import MissingTrainingDependencyError
from olive_oil.publish import (
    PrivacyBoundaryError,
    PublishArtifactError,
    PublishError,
    PublishOptions,
    SafetyGateFailedError,
    format_publish_summary,
    run_publish,
)
from olive_oil.replay import (
    ReplayBufferEntry,
    format_ingest_summary,
    format_replay_summary,
    ingest_records,
    load_replay_buffer,
    replay_buffer_path,
    run_replay,
)
from olive_oil.scheduled_train import (
    ScheduledTrainError,
    ScheduledTrainOptions,
    format_scheduled_train_report,
    run_scheduled_train,
)
from olive_oil.schema import CheckRequest
from olive_oil.server import serve
from olive_oil.setfit_scorer import (
    MissingSetFitDependencyError,
    SetFitBackend,
    SetFitTrainingError,
)
from olive_oil.shadow import (
    format_shadow_report,
    load_shadow_records,
    shadow_log_path,
    summarize_shadow_records,
)
from olive_oil.smoke_train import (
    SmokeTrainError,
    SmokeTrainOptions,
    format_smoke_train_summary,
    run_smoke_train,
)
from olive_oil.training_manifest import IncrementalAdapterError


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
    eval_parser.add_argument(
        "--setfit-model",
        default=None,
        help="Optional trained SetFit artifact path to attach during evaluation.",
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

    smoke_train_parser = subparsers.add_parser(
        "smoke-train",
        help=(
            "Run an end-to-end LoRA -> GGUF -> Ollama -> eval smoke test on a small synthetic "
            "batch without modifying active production config."
        ),
    )
    smoke_train_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    smoke_train_parser.add_argument(
        "--num-examples",
        type=int,
        default=60,
        help="Number of synthetic non-frozen examples to generate (default: 60).",
    )
    smoke_train_parser.add_argument(
        "--dataset",
        dest="dataset_path",
        type=Path,
        default=None,
        help="Optional path to an existing synthetic JSONL dataset instead of generating one.",
    )
    smoke_train_parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run artifact directory (default: <storage.data_dir>/runs/smoke-<timestamp>).",
    )
    smoke_train_parser.add_argument(
        "--base-model-hf",
        default=None,
        help="Clean base pre-trained HF model ID/path (defaults to training.base_model_hf).",
    )
    smoke_train_parser.add_argument(
        "--model-tag",
        default=None,
        help="Ollama model tag for the imported smoke candidate.",
    )
    smoke_train_parser.add_argument(
        "--backend",
        choices=("hf-peft-trl", "synthetic-mock"),
        default="hf-peft-trl",
        help="Training backend ('hf-peft-trl' or 'synthetic-mock').",
    )
    smoke_train_parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run full smoke-train pipeline end-to-end on CPU using synthetic-mock LoRA, "
            "dry-run GGUF export, and mock Ollama import."
        ),
    )
    smoke_train_parser.add_argument(
        "--export-dry-run",
        action="store_true",
        help="Run export_gguf.sh with --dry-run.",
    )
    smoke_train_parser.add_argument(
        "--ollama-importer",
        choices=("auto", "cli", "mock"),
        default="auto",
        help="How to import the generated Modelfile into Ollama (default: auto).",
    )
    smoke_train_parser.add_argument(
        "--suite",
        default="frozen",
        help="Frozen evaluation suite to run against the smoke candidate (default: frozen).",
    )
    smoke_train_parser.add_argument(
        "--public-frozen-dir",
        type=Path,
        default=None,
        help="Override public frozen validation suite directory.",
    )
    smoke_train_parser.add_argument(
        "--private-frozen-dir",
        type=Path,
        default=None,
        help="Override private frozen regression directory.",
    )
    smoke_train_parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Training epochs for smoke run (default: 1).",
    )
    smoke_train_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for synthetic generation and training (default: 42).",
    )
    smoke_train_parser.add_argument(
        "--require-eval-pass",
        action="store_true",
        help="Exit non-zero if the smoke candidate does not clear the production safety gate.",
    )
    smoke_train_parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit smoke-train summary as machine-readable JSON.",
    )

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Ingest audited caller outcomes into the redacted selective-label Replay Buffer.",
    )
    ingest_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    ingest_parser.add_argument(
        "--adapter",
        choices=("pizza-delivery", "jsonl"),
        required=True,
        help="Feedback source adapter ('pizza-delivery' or 'jsonl').",
    )
    ingest_parser.add_argument(
        "--source",
        default=None,
        help=(
            "Source path (SQLite ledger/data_dir for 'pizza-delivery', "
            "or JSONL file path for 'jsonl')."
        ),
    )
    ingest_parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional artifacts directory for 'pizza-delivery' (default: ledger parent dir).",
    )
    ingest_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Override Replay Buffer output path "
            "(default: <storage.data_dir>/private/replay_buffer.jsonl)."
        ),
    )
    ingest_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for ~50/50 balanced sampling of good merges (default: 42).",
    )
    ingest_parser.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )

    replay_parser = subparsers.add_parser(
        "replay",
        help=(
            "Replay historical requests through CheckHandler (with shadow replay when configured) "
            "without mutating caller state."
        ),
    )
    replay_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    replay_parser.add_argument(
        "--adapter",
        choices=("replay-buffer", "jsonl", "pizza-delivery"),
        default="replay-buffer",
        help="Historical source adapter (default: replay-buffer).",
    )
    replay_parser.add_argument(
        "--source",
        default=None,
        help=(
            "Source path (replay_buffer.jsonl, generic JSONL file, or pizza-delivery SQLite/dir)."
        ),
    )
    replay_parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional artifacts directory for '--adapter pizza-delivery'.",
    )
    replay_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of historical requests to replay.",
    )
    replay_parser.add_argument(
        "--repo",
        default=None,
        help="Filter historical requests to a specific repo.",
    )
    replay_parser.add_argument(
        "--source-id",
        dest="source_id",
        default=None,
        help="Filter historical requests to a single source_id.",
    )
    replay_parser.add_argument(
        "--model",
        default=None,
        help="Override inference.model for this replay run.",
    )
    replay_parser.add_argument(
        "--shadow-model",
        dest="shadow_model",
        default=None,
        help="Override inference.shadow_model to log shadow replay disagreements.",
    )
    replay_parser.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )
    replay_parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the machine-readable JSON replay summary.",
    )

    sched_parser = subparsers.add_parser(
        "scheduled-train",
        help=(
            "Sync feedback into the Replay Buffer, dispatch the volume-appropriate adaptation "
            "tier (N < 50 few-shot + DSPy), gate on the frozen suite, and stage passing "
            "candidates for shadow review without auto-promoting active config."
        ),
    )
    sched_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    sched_parser.add_argument(
        "--adapter",
        choices=("none", "pizza-delivery", "jsonl"),
        default="none",
        help="Optional feedback adapter to sync before training (default: none).",
    )
    sched_parser.add_argument(
        "--source",
        default=None,
        help=(
            "Feedback source path (SQLite ledger/data_dir for 'pizza-delivery' or JSONL file "
            "for 'jsonl')."
        ),
    )
    sched_parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional artifacts directory for '--adapter pizza-delivery'.",
    )
    sched_parser.add_argument(
        "--replay-buffer",
        type=Path,
        default=None,
        help=(
            "Override Replay Buffer path "
            "(default: <storage.data_dir>/private/replay_buffer.jsonl)."
        ),
    )
    sched_parser.add_argument(
        "--suite",
        default="frozen",
        help="Frozen evaluation suite to gate candidates on (default: frozen).",
    )
    sched_parser.add_argument(
        "--public-frozen-dir",
        type=Path,
        default=None,
        help="Override public frozen validation suite directory.",
    )
    sched_parser.add_argument(
        "--private-frozen-dir",
        type=Path,
        default=None,
        help="Override private frozen regression directory.",
    )
    sched_parser.add_argument(
        "--backend",
        choices=("auto", "dspy", "local"),
        default="auto",
        help="DSPy optimizer backend for cold-start/mid runs (default: auto).",
    )
    sched_parser.add_argument(
        "--setfit-backend",
        choices=("auto", "setfit", "local-cpu"),
        default="auto",
        help="SetFit auxiliary risk scorer backend for mid-volume runs (default: auto).",
    )
    sched_parser.add_argument(
        "--max-exemplars",
        type=int,
        default=6,
        help="Maximum curated few-shot exemplars in candidate bundle (default: 6).",
    )
    sched_parser.add_argument(
        "--offline",
        action="store_true",
        help="Run DSPy candidate scoring offline without calling Ollama chat/embed.",
    )
    sched_parser.add_argument(
        "--lora-backend",
        choices=("hf-peft-trl", "synthetic-mock"),
        default="hf-peft-trl",
        help="LoRA trainer backend for N >= min_real_samples_for_lora runs (default: hf-peft-trl).",
    )
    sched_parser.add_argument(
        "--lora-dry-run",
        action="store_true",
        help=(
            "Run the full_replay_lora tier with synthetic-mock LoRA, dry-run GGUF export, "
            "and mock Ollama Modelfile import."
        ),
    )
    sched_parser.add_argument(
        "--ollama-importer",
        choices=("auto", "cli", "mock"),
        default="auto",
        help="How to import exported LoRA Modelfile into Ollama (default: auto).",
    )
    sched_parser.add_argument(
        "--cloud-timeout-secs",
        type=int,
        default=None,
        help="Override cloud GPU job timeout in seconds for full_replay_lora runs.",
    )
    sched_parser.add_argument(
        "--publish-hf",
        action="store_true",
        help=(
            "Optionally publish passing full_replay_lora candidates to Hugging Face Hub "
            "(enforces private repo when trained on private Replay Buffer data)."
        ),
    )
    sched_parser.add_argument(
        "--publish-dry-run",
        action="store_true",
        help="Stage Hugging Face Model Card & bundle without uploading when --publish-hf is set.",
    )
    sched_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    sched_parser.add_argument(
        "--format",
        dest="output_format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text).",
    )

    publish_parser = subparsers.add_parser(
        "publish",
        help=(
            "Validate safety-gate eval report and data-privacy boundary, generate an "
            "Apache-2.0 Model Card, and stage/upload a release to Hugging Face Hub."
        ),
    )
    publish_parser.add_argument(
        "--config",
        dest="sub_config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    publish_parser.add_argument(
        "--manifest",
        dest="manifest_path",
        type=Path,
        required=True,
        help="Path to training-manifest.json.",
    )
    publish_parser.add_argument(
        "--eval-report",
        dest="eval_report_path",
        type=Path,
        default=None,
        help="Path to eval-report.json.",
    )
    publish_parser.add_argument(
        "--hf-repo",
        default=None,
        help="Target Hugging Face repository ID (overrides training.hf_repo).",
    )
    publish_vis = publish_parser.add_mutually_exclusive_group()
    publish_vis.add_argument(
        "--private",
        dest="visibility",
        action="store_const",
        const=True,
        help="Target a private Hugging Face repository.",
    )
    publish_vis.add_argument(
        "--public",
        dest="visibility",
        action="store_const",
        const=False,
        help="Target a public Hugging Face repository (refused if manifest contains private data).",
    )
    publish_parser.set_defaults(visibility=None)
    publish_parser.add_argument(
        "--release-tag",
        default=None,
        help="Optional release version tag (e.g. model-v0.1.0).",
    )
    publish_parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Directory where staged artifacts and generated README.md are written.",
    )
    publish_parser.add_argument(
        "--skip-merged",
        action="store_true",
        help="Do not stage merged full weights.",
    )
    publish_parser.add_argument(
        "--commit-message",
        default=None,
        help="Custom Hugging Face commit message.",
    )
    publish_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all gates, generate Model Card, and stage files without uploading.",
    )
    publish_parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit publish summary as machine-readable JSON.",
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
            setfit_model=args.setfit_model,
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

    if args.command == "smoke-train":
        effective_backend: Literal["hf-peft-trl", "synthetic-mock"] = (
            "synthetic-mock"
            if args.dry_run
            else cast(Literal["hf-peft-trl", "synthetic-mock"], args.backend)
        )
        effective_export_dry_run = bool(args.dry_run or args.export_dry_run)
        effective_importer: Literal["auto", "cli", "mock"] = (
            "mock"
            if args.dry_run
            else cast(Literal["auto", "cli", "mock"], args.ollama_importer)
        )
        smoke_options = SmokeTrainOptions(
            num_examples=args.num_examples,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            base_model_hf=args.base_model_hf,
            model_tag=args.model_tag,
            backend=effective_backend,
            export_dry_run=effective_export_dry_run,
            ollama_importer_mode=effective_importer,
            eval_suite=args.suite,
            public_frozen_dir=args.public_frozen_dir,
            private_frozen_dir=args.private_frozen_dir,
            epochs=args.epochs,
            seed=args.seed,
            require_eval_pass=args.require_eval_pass,
        )
        try:
            smoke_summary = run_smoke_train(config, smoke_options)
        except FrozenLeakageError as exc:
            err_stream.write(f"frozen leakage guard failed: {exc}\n")
            return 3
        except IncrementalAdapterError as exc:
            err_stream.write(f"clean base-weight guard failed: {exc}\n")
            return 4
        except MissingTrainingDependencyError as exc:
            err_stream.write(f"missing training dependency: {exc}\n")
            return 5
        except (SmokeTrainError, FileNotFoundError, ValueError, ValidationError) as exc:
            err_stream.write(f"smoke-train failed: {exc}\n")
            return 1

        if args.json_output:
            out_stream.write(smoke_summary.model_dump_json(indent=2) + "\n")
        else:
            out_stream.write(format_smoke_train_summary(smoke_summary))

        if args.require_eval_pass and not smoke_summary.eval_passed:
            return 1
        return 0

    if args.command == "publish":
        publish_options = PublishOptions(
            manifest_path=args.manifest_path,
            eval_report_path=args.eval_report_path,
            hf_repo=args.hf_repo,
            private=args.visibility,
            release_tag=args.release_tag,
            staging_dir=args.staging_dir,
            include_merged=not args.skip_merged,
            dry_run=args.dry_run,
            commit_message=args.commit_message,
        )
        try:
            publish_summary = run_publish(config, publish_options)
        except PrivacyBoundaryError as exc:
            err_stream.write(f"privacy boundary check failed: {exc}\n")
            return 3
        except SafetyGateFailedError as exc:
            err_stream.write(f"safety-gate check failed: {exc}\n")
            return 4
        except PublishArtifactError as exc:
            err_stream.write(f"publish artifact check failed: {exc}\n")
            return 5
        except (PublishError, FileNotFoundError, ValueError, ValidationError) as exc:
            err_stream.write(f"publish failed: {exc}\n")
            return 1

        if args.json_output:
            out_stream.write(publish_summary.model_dump_json(indent=2) + "\n")
        else:
            out_stream.write(format_publish_summary(publish_summary))
        return 0

    if args.command == "ingest":
        try:
            if args.adapter == "pizza-delivery":
                pd_adapter = PizzaDeliveryAdapter(
                    args.source,
                    artifacts_dir=args.artifacts_dir,
                )
                source_label = str(pd_adapter.db_path)
                feedback_records = pd_adapter.load_records()
            else:
                if not args.source:
                    err_stream.write("error: --source is required when using --adapter jsonl\n")
                    return 2
                jsonl_adapter = JsonlFeedbackAdapter(args.source)
                source_label = str(jsonl_adapter.path)
                feedback_records = jsonl_adapter.load_records()
        except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
            err_stream.write(f"error loading feedback source: {exc}\n")
            return 2

        summary = ingest_records(
            feedback_records,
            config,
            adapter_name=args.adapter,
            source_label=source_label,
            buffer_path=args.output,
            seed=args.seed,
        )
        if args.output_format == "json":
            out_stream.write(summary.model_dump_json(indent=2) + "\n")
        else:
            out_stream.write(format_ingest_summary(summary))
        return 0

    if args.command == "replay":
        replay_items: list[FeedbackRecord | ReplayBufferEntry]
        try:
            if args.adapter == "replay-buffer":
                resolved_src = (
                    Path(args.source).expanduser()
                    if args.source
                    else replay_buffer_path(config)
                )
                if not resolved_src.is_file():
                    err_stream.write(f"error: replay buffer file not found: {resolved_src}\n")
                    return 2
                source_label = str(resolved_src)
                replay_items = list(load_replay_buffer(resolved_src))
            elif args.adapter == "jsonl":
                if not args.source:
                    err_stream.write("error: --source is required when using --adapter jsonl\n")
                    return 2
                source_label = str(Path(args.source).expanduser())
                replay_items = list(load_replay_requests_from_jsonl(args.source))
            else:
                pd_adapter = PizzaDeliveryAdapter(
                    args.source,
                    artifacts_dir=args.artifacts_dir,
                )
                source_label = str(pd_adapter.db_path)
                replay_items = list(pd_adapter.load_records())
        except (FileNotFoundError, ValueError, sqlite3.Error) as exc:
            err_stream.write(f"error loading replay source: {exc}\n")
            return 2

        if args.repo:
            replay_items = [item for item in replay_items if item.request.repo == args.repo]
        if args.source_id:
            replay_items = [
                item for item in replay_items if item.request.source_id == args.source_id
            ]
        if args.limit is not None:
            replay_items = replay_items[: max(0, args.limit)]

        replay_config = config.model_copy(deep=True)
        if args.model:
            replay_config.inference.model = args.model
        if args.shadow_model is not None:
            replay_config.inference.shadow_model = args.shadow_model

        replay_summary = run_replay(
            replay_items,
            replay_config,
            adapter_name=args.adapter,
            source_label=source_label,
        )

        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                replay_summary.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )

        if args.output_format == "json":
            out_stream.write(replay_summary.model_dump_json(indent=2) + "\n")
        else:
            out_stream.write(format_replay_summary(replay_summary))
        return 0 if replay_summary.error_count == 0 else 1

    if args.command == "scheduled-train":
        effective_lora_backend: Literal["hf-peft-trl", "synthetic-mock"] = (
            "synthetic-mock"
            if args.lora_dry_run
            else cast(Literal["hf-peft-trl", "synthetic-mock"], args.lora_backend)
        )
        effective_sched_importer: Literal["auto", "cli", "mock"] = (
            "mock"
            if args.lora_dry_run
            else cast(Literal["auto", "cli", "mock"], args.ollama_importer)
        )
        sched_options = ScheduledTrainOptions(
            adapter=cast(Literal["none", "pizza-delivery", "jsonl"], args.adapter),
            source=args.source,
            artifacts_dir=args.artifacts_dir,
            replay_buffer_path=args.replay_buffer,
            eval_suite=args.suite,
            public_frozen_dir=args.public_frozen_dir,
            private_frozen_dir=args.private_frozen_dir,
            dspy_backend=cast(Literal["auto", "dspy", "local"], args.backend),
            setfit_backend=cast(SetFitBackend, args.setfit_backend),
            max_exemplars=args.max_exemplars,
            offline=args.offline,
            seed=args.seed,
            lora_backend=effective_lora_backend,
            lora_export_dry_run=bool(args.lora_dry_run),
            ollama_importer_mode=effective_sched_importer,
            cloud_timeout_secs=args.cloud_timeout_secs,
            publish_to_hf=bool(args.publish_hf),
            publish_dry_run=bool(args.publish_dry_run),
        )
        try:
            sched_report = run_scheduled_train(config, sched_options)
        except FrozenLeakageError as exc:
            err_stream.write(f"frozen leakage guard failed: {exc}\n")
            return 3
        except PrivacyBoundaryError as exc:
            err_stream.write(f"privacy boundary check failed: {exc}\n")
            return 3
        except IncrementalAdapterError as exc:
            err_stream.write(f"clean base-weight guard failed: {exc}\n")
            return 4
        except SafetyGateFailedError as exc:
            err_stream.write(f"safety-gate check failed: {exc}\n")
            return 4
        except (
            MissingDSPyDependencyError,
            MissingSetFitDependencyError,
            MissingTrainingDependencyError,
        ) as exc:
            err_stream.write(f"missing optional training dependency: {exc}\n")
            return 5
        except CloudRunnerError as exc:
            err_stream.write(f"cloud runner failed: {exc}\n")
            return 6
        except (
            ScheduledTrainError,
            SetFitTrainingError,
            PublishError,
            FileNotFoundError,
            ValueError,
            ValidationError,
            sqlite3.Error,
        ) as exc:
            err_stream.write(f"scheduled-train failed: {exc}\n")
            return 2

        if args.output_format == "json":
            out_stream.write(sched_report.model_dump_json(indent=2) + "\n")
        else:
            out_stream.write(format_scheduled_train_report(sched_report))

        if sched_report.status == "rejected":
            return 1
        return 0

    err_stream.write(f"unknown command: {args.command}\n")
    return 2


def entrypoint() -> None:
    """Console script wrapper exiting with the integer status from main()."""
    raise SystemExit(main())
