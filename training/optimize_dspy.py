#!/usr/bin/env python3
"""Standalone DSPy prompt & exemplar optimizer (`training/optimize_dspy.py`) for Olive Oil.

Runs locally on CPU + Ollama over the non-frozen Replay Buffer split, enforces
``assert_no_frozen_leakage`` before creating any artifacts, and writes a candidate
prompt/exemplar bundle under ``<storage.data_dir>/runs/dspy-...``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

# Allow running directly (`python training/optimize_dspy.py ...`) without editable install.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from olive_oil.config import load_config  # noqa: E402
from olive_oil.dspy_opt import (  # noqa: E402
    DSPyOptimizeOptions,
    MissingDSPyDependencyError,
    run_optimize_dspy,
)
from olive_oil.leakage import FrozenLeakageError  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="optimize_dspy.py",
        description=(
            "Optimize Olive Oil Stage B instructions and few-shot exemplars strictly on "
            "the non-frozen Replay Buffer split with mandatory frozen-suite leakage checks."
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
        help="Run artifact directory (default: <storage.data_dir>/runs/dspy-<timestamp>).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional explicit run identifier.",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "dspy", "local"),
        default="auto",
        help="Optimizer backend: 'auto' (dspy if installed else local), 'dspy', or 'local'.",
    )
    parser.add_argument(
        "--max-exemplars",
        type=int,
        default=6,
        help="Maximum curated few-shot exemplars to embed in the bundle (default: 6).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run deterministically on CPU without calling Ollama chat/embed endpoints.",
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
        help="Emit optimization summary as machine-readable JSON.",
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

    options = DSPyOptimizeOptions(
        replay_buffer_path=args.replay_buffer,
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        run_id=args.run_id,
        backend=args.backend,
        max_exemplars=args.max_exemplars,
        offline=args.offline,
        public_frozen_dir=args.public_frozen_dir,
        private_frozen_dir=args.private_frozen_dir,
        seed=args.seed,
    )

    try:
        result = run_optimize_dspy(config, options)
    except FrozenLeakageError as exc:
        err_stream.write(f"frozen leakage guard failed: {exc}\n")
        return 3
    except MissingDSPyDependencyError as exc:
        err_stream.write(f"missing dspy dependency: {exc}\n")
        return 5
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        err_stream.write(f"dspy optimization error: {exc}\n")
        return 2

    if args.json_output:
        out_stream.write(result.model_dump_json(indent=2) + "\n")
    else:
        out_stream.write(
            f"DSPy prompt optimization complete ({result.bundle.optimizer_backend})\n"
            f"- run_id:        {result.run_id}\n"
            f"- base_model:    {result.bundle.base_model}\n"
            f"- train_samples: {result.bundle.train_sample_count}\n"
            f"- exemplars:     {len(result.bundle.exemplars)}\n"
            f"- train_score:   {result.bundle.train_score:.4f}\n"
            f"- bundle_path:   {result.bundle_path}\n"
            f"- bank_path:     {result.bank_path}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
