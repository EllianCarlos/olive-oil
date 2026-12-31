#!/usr/bin/env python3
"""Standalone ephemeral cloud GPU LoRA runner (`training/cloud_runner.py`) for Olive Oil.

Supports configurable AWS, GCP, Azure, and local execution from `[training]` in
`olive-oil.toml` with zero hardcoded cloud accounts, regions, buckets, or instance types.
Always retrains from clean base pre-trained weights over the redacted Replay Buffer +
synthetic rare-class anchors, enforces `assert_no_frozen_leakage`, and unconditionally
terminates the rented VM on success, crash, upload failure, or timeout.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TextIO, cast

from pydantic import ValidationError

# Allow running directly (`python training/cloud_runner.py ...`) without editable install.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from olive_oil.cloud_runner import (  # noqa: E402
    CloudRunnerError,
    CloudRunOptions,
    ProviderName,
    format_cloud_run_result,
    run_cloud_lora_job,
)
from olive_oil.config import load_config  # noqa: E402
from olive_oil.leakage import FrozenLeakageError  # noqa: E402
from olive_oil.lora_trainer import MissingTrainingDependencyError  # noqa: E402
from olive_oil.training_manifest import IncrementalAdapterError  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cloud_runner.py",
        description=(
            "Boot an ephemeral cloud GPU VM (AWS/GCP/Azure/local), upload the redacted "
            "Replay Buffer + synthetic rare-class anchors, run full-replay LoRA from clean "
            "base pre-trained weights, export GGUFs + Modelfile, upload artifacts, and "
            "unconditionally terminate the VM."
        ),
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    parser.add_argument(
        "--replay-buffer",
        type=Path,
        default=None,
        help=(
            "Path to replay_buffer.jsonl "
            "(default: <storage.data_dir>/private/replay_buffer.jsonl)."
        ),
    )
    parser.add_argument(
        "--dataset",
        dest="datasets",
        type=Path,
        action="append",
        default=None,
        help="Optional explicit labeled JSONL/JSON dataset path (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run artifact directory (default: <storage.data_dir>/runs/lora-<timestamp>).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run identifier.",
    )
    parser.add_argument(
        "--provider",
        choices=("aws", "gcp", "azure", "local"),
        default=None,
        help="Override training.provider from olive-oil.toml.",
    )
    parser.add_argument(
        "--instance-type",
        default=None,
        help="Override training.instance_type from olive-oil.toml.",
    )
    spot_group = parser.add_mutually_exclusive_group()
    spot_group.add_argument(
        "--spot",
        dest="spot",
        action="store_const",
        const=True,
        help="Request spot/preemptible GPU VM.",
    )
    spot_group.add_argument(
        "--on-demand",
        dest="spot",
        action="store_const",
        const=False,
        help="Request on-demand GPU VM.",
    )
    parser.set_defaults(spot=None)
    parser.add_argument(
        "--artifact-bucket",
        default=None,
        help="Override training.artifact_bucket (s3://, gs://, az://, or local dir).",
    )
    parser.add_argument(
        "--base-model-hf",
        default=None,
        help="Clean base pre-trained HF model ID/path (defaults to training.base_model_hf).",
    )
    parser.add_argument(
        "--resume-from-adapter",
        default=None,
        help="Disallowed: passing an adapter checkpoint fails fast (no LoRA-on-LoRA).",
    )
    parser.add_argument(
        "--backend",
        choices=("hf-peft-trl", "synthetic-mock"),
        default="hf-peft-trl",
        help="LoRA trainer backend ('hf-peft-trl' or 'synthetic-mock').",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with synthetic-mock trainer and dry-run GGUF export.",
    )
    parser.add_argument(
        "--export-dry-run",
        action="store_true",
        help="Pass --dry-run to training/export_gguf.sh.",
    )
    parser.add_argument(
        "--timeout-secs",
        type=int,
        default=None,
        help="Command/job timeout in seconds (defaults to training.job_timeout_secs).",
    )
    parser.add_argument(
        "--termination-retries",
        type=int,
        default=None,
        help="Max VM termination attempts on teardown (defaults to training.termination_retries).",
    )
    parser.add_argument(
        "--anchors-per-reason",
        type=int,
        default=None,
        help="Synthetic rare-class anchors per HoldReason (defaults to config).",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--public-frozen-dir",
        type=Path,
        default=None,
        help="Override public frozen validation suite directory for leakage checking.",
    )
    parser.add_argument(
        "--private-frozen-dir",
        type=Path,
        default=None,
        help="Override private frozen regression directory for leakage checking.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit cloud run result as machine-readable JSON.",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    try:
        config = load_config(args.config_path)
    except (FileNotFoundError, ValidationError, ValueError) as exc:
        err_stream.write(f"error loading config: {exc}\n")
        return 2

    effective_backend: Literal["hf-peft-trl", "synthetic-mock"] = (
        "synthetic-mock"
        if args.dry_run
        else cast(Literal["hf-peft-trl", "synthetic-mock"], args.backend)
    )
    effective_export_dry_run = bool(args.dry_run or args.export_dry_run)

    options = CloudRunOptions(
        replay_buffer_path=args.replay_buffer,
        dataset_paths=args.datasets,
        output_dir=args.output_dir,
        run_id=args.run_id,
        provider=cast(ProviderName | None, args.provider),
        instance_type=args.instance_type,
        spot=args.spot,
        artifact_bucket=args.artifact_bucket,
        base_model_hf=args.base_model_hf,
        resume_from_adapter=args.resume_from_adapter,
        backend=effective_backend,
        export_dry_run=effective_export_dry_run,
        timeout_secs=args.timeout_secs,
        termination_retries=args.termination_retries,
        anchors_per_reason=args.anchors_per_reason,
        epochs=args.epochs,
        seed=args.seed,
        public_frozen_dir=args.public_frozen_dir,
        private_frozen_dir=args.private_frozen_dir,
    )

    try:
        result = run_cloud_lora_job(config, options)
    except FrozenLeakageError as exc:
        err_stream.write(f"frozen leakage guard failed: {exc}\n")
        return 3
    except IncrementalAdapterError as exc:
        err_stream.write(f"clean base-weight guard failed: {exc}\n")
        return 4
    except MissingTrainingDependencyError as exc:
        err_stream.write(f"missing training dependency: {exc}\n")
        return 5
    except CloudRunnerError as exc:
        err_stream.write(f"cloud runner failed: {exc}\n")
        return 6
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        err_stream.write(f"cloud runner input error: {exc}\n")
        return 2

    if args.json_output:
        out_stream.write(result.model_dump_json(indent=2) + "\n")
    else:
        out_stream.write(format_cloud_run_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
