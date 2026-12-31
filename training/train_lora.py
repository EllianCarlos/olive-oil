#!/usr/bin/env python3
"""Standalone full-replay LoRA trainer (`training/train_lora.py`) for Olive Oil.

Always initializes from clean base pre-trained weights (never incremental LoRA-on-LoRA),
enforces ``assert_no_frozen_leakage`` before touching any model, and emits a validated
``training-manifest.json``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

# Allow running directly (`python training/train_lora.py ...`) without requiring editable install.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from olive_oil.config import load_config  # noqa: E402
from olive_oil.leakage import FrozenLeakageError  # noqa: E402
from olive_oil.lora_trainer import (  # noqa: E402
    LoRATrainOptions,
    MissingTrainingDependencyError,
    run_train_lora,
)
from olive_oil.training_manifest import IncrementalAdapterError  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_lora.py",
        description=(
            "Train a full-replay Olive Oil LoRA adapter from clean base pre-trained weights "
            "with mandatory frozen-suite leakage protection."
        ),
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    parser.add_argument(
        "--dataset",
        dest="datasets",
        type=Path,
        action="append",
        required=True,
        help="Path to a labeled training JSONL/JSON dataset (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output run directory (default: <storage.data_dir>/runs/lora-<timestamp>).",
    )
    parser.add_argument(
        "--base-model-hf",
        default=None,
        help="Clean base pre-trained Hugging Face model ID or local base dir.",
    )
    parser.add_argument(
        "--resume-from-adapter",
        default=None,
        help="Disallowed: passing an adapter checkpoint fails fast (no LoRA-on-LoRA).",
    )
    parser.add_argument(
        "--run-kind",
        choices=("smoke_train", "full_replay_lora"),
        default="full_replay_lora",
        help="Training run classification recorded in training-manifest.json.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run identifier.",
    )
    parser.add_argument(
        "--backend",
        choices=("hf-peft-trl", "synthetic-mock"),
        default="hf-peft-trl",
        help="Training backend ('hf-peft-trl' for real GPU/PEFT or 'synthetic-mock' for dry runs).",
    )
    parser.add_argument(
        "--public-frozen-dir",
        type=Path,
        default=None,
        help="Override public frozen validation directory for leakage checking.",
    )
    parser.add_argument(
        "--private-frozen-dir",
        type=Path,
        default=None,
        help="Override private frozen regression directory for leakage checking.",
    )
    parser.add_argument(
        "--contains-private-data",
        action="store_true",
        help="Force contains_private_data=true in training-manifest.json.",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha scaling.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Optimizer LR.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size.")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Max token length.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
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

    output_dir = args.output_dir
    if output_dir is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        output_dir = Path(config.storage.data_dir).expanduser() / "runs" / f"lora-{stamp}"

    options = LoRATrainOptions(
        dataset_paths=args.datasets,
        output_dir=output_dir,
        base_model_hf=args.base_model_hf,
        resume_from_adapter=args.resume_from_adapter,
        run_kind=args.run_kind,
        run_id=args.run_id,
        backend=args.backend,
        public_frozen_dir=args.public_frozen_dir,
        private_frozen_dir=args.private_frozen_dir,
        contains_private_data=args.contains_private_data,
        epochs=args.epochs,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        seed=args.seed,
    )

    try:
        result = run_train_lora(config, options)
    except FrozenLeakageError as exc:
        err_stream.write(f"frozen leakage guard failed: {exc}\n")
        return 3
    except IncrementalAdapterError as exc:
        err_stream.write(f"clean base-weight guard failed: {exc}\n")
        return 4
    except MissingTrainingDependencyError as exc:
        err_stream.write(f"missing training dependency: {exc}\n")
        return 5
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        err_stream.write(f"training error: {exc}\n")
        return 2

    counts = result.manifest.sample_counts
    out_stream.write(
        f"LoRA training complete ({result.manifest.backend})\n"
        f"- run_id: {result.manifest.run_id}\n"
        f"- base_model_hf: {result.manifest.base_model_hf}\n"
        f"- samples: {counts.total} (hold={counts.hold}, merge={counts.merge})\n"
        f"- contains_private_data: {result.manifest.contains_private_data}\n"
        f"- adapter_dir: {result.adapter_dir}\n"
        f"- manifest: {result.manifest_path}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
