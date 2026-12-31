#!/usr/bin/env python3
"""Standalone SetFit auxiliary risk scorer trainer (`training/train_setfit.py`) for Olive Oil.

Trains a contrastive SetFit risk scorer on CPU strictly over the non-frozen Replay Buffer split,
enforces ``assert_no_frozen_leakage`` before creating any run directory, and persists versioned
artifacts under ``<storage.data_dir>/runs/setfit-...``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

# Allow running directly (`python training/train_setfit.py ...`) without editable install.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from olive_oil.config import load_config  # noqa: E402
from olive_oil.leakage import FrozenLeakageError  # noqa: E402
from olive_oil.setfit_scorer import (  # noqa: E402
    MissingSetFitDependencyError,
    SetFitTrainingError,
    SetFitTrainOptions,
    run_train_setfit,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_setfit.py",
        description=(
            "Train Olive Oil's SetFit auxiliary risk scorer on CPU strictly over the non-frozen "
            "Replay Buffer split with mandatory frozen-suite leakage checks."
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
        type=Path,
        default=None,
        help="Explicit labeled JSONL/JSON dataset (strictly checked against frozen suite).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Run artifact directory (default: <storage.data_dir>/runs/setfit-<timestamp>).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run identifier.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "setfit", "local-cpu"),
        default="auto",
        help=(
            "SetFit backend: 'auto' (setfit if installed else local-cpu), "
            "'setfit', or 'local-cpu'."
        ),
    )
    parser.add_argument(
        "--sentence-transformer-model",
        default=None,
        help="Sentence-transformer base model ID for the 'setfit' backend.",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=8,
        help="Contrastive training iterations (default: 8).",
    )
    parser.add_argument(
        "--projection-dim",
        type=int,
        default=16,
        help="Contrastive projection dimension for 'local-cpu' backend (default: 16).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministically on CPU without network/Ollama calls.",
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
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit training summary as machine-readable JSON.",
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

    options = SetFitTrainOptions(
        replay_buffer_path=args.replay_buffer,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        run_id=args.run_id,
        backend=args.backend,
        sentence_transformer_model=args.sentence_transformer_model,
        offline=args.offline,
        num_iterations=args.num_iterations,
        projection_dim=args.projection_dim,
        public_frozen_dir=args.public_frozen_dir,
        private_frozen_dir=args.private_frozen_dir,
        seed=args.seed,
    )

    try:
        result = run_train_setfit(config, options)
    except FrozenLeakageError as exc:
        err_stream.write(f"frozen leakage guard failed: {exc}\n")
        return 3
    except MissingSetFitDependencyError as exc:
        err_stream.write(f"missing setfit dependency: {exc}\n")
        return 5
    except (SetFitTrainingError, FileNotFoundError, ValueError, ValidationError) as exc:
        err_stream.write(f"setfit training error: {exc}\n")
        return 2

    if args.json_output:
        out_stream.write(result.model_dump_json(indent=2) + "\n")
    else:
        out_stream.write(
            f"SetFit auxiliary risk scorer training complete ({result.artifact.backend})\n"
            f"- run_id:            {result.run_id}\n"
            f"- embedding_model:   {result.artifact.embedding_model}\n"
            f"- train_samples:     {result.artifact.train_sample_count} "
            f"(hold={result.artifact.hold_sample_count}, "
            f"merge={result.artifact.merge_sample_count})\n"
            f"- contrastive_pairs: {result.artifact.contrastive_pairs_count}\n"
            f"- train_accuracy:    {result.artifact.train_accuracy:.4f}\n"
            f"- train_brier_score: {result.artifact.train_brier_score:.4f}\n"
            f"- artifact_path:     {result.artifact_path}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
