#!/usr/bin/env python3
"""Standalone runner for Olive Oil's Day-1 multi-model pre-trained judge benchmark."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

# Allow running directly (`python eval/benchmark.py ...`) without requiring editable install.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from olive_oil.benchmark import (  # noqa: E402
    BenchmarkOptions,
    parse_candidate_args,
    run_benchmark_command,
)
from olive_oil.config import load_config  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmark.py",
        description=(
            "Benchmark configured candidate Ollama judges against the immutable frozen "
            "validation suite via `olive-oil eval` and select the Day-1 default model."
        ),
    )
    parser.add_argument("--config", dest="config_path", default=None, help="Path to olive-oil.toml")
    parser.add_argument(
        "--candidates",
        default=None,
        help=(
            "Comma-separated list of candidate model tags "
            "(defaults to [benchmark].candidates / the 5 Day-1 candidates)."
        ),
    )
    parser.add_argument(
        "--candidate",
        dest="repeated_candidates",
        action="append",
        default=None,
        help="Candidate model tag to include (may be passed multiple times).",
    )
    parser.add_argument(
        "--suite",
        default="frozen",
        help="Suite to run: 'frozen' (public + private), 'public', 'private', or a directory path.",
    )
    parser.add_argument(
        "--public-dir",
        type=Path,
        default=None,
        help="Override public frozen suite directory (default: eval/frozen_public).",
    )
    parser.add_argument(
        "--private-dir",
        type=Path,
        default=None,
        help="Override private frozen regression directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for benchmark reports (default: <data_dir>/logs/benchmark).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Explicit output path for benchmark-report.json.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Explicit output path for Markdown comparison report.",
    )
    parser.add_argument(
        "--update-config",
        type=Path,
        default=None,
        help=(
            "Update [inference].model in this TOML config file when a candidate passes "
            "the Day-1 exit bar."
        ),
    )
    parser.add_argument(
        "--skip-availability-check",
        action="store_true",
        help="Skip Ollama /api/tags availability check and evaluate every candidate directly.",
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

    options = BenchmarkOptions(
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
    return run_benchmark_command(config, options, stdout=out_stream, stderr=err_stream)


if __name__ == "__main__":
    raise SystemExit(main())
