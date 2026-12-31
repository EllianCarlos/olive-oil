#!/usr/bin/env python3
"""Standalone runner for Olive Oil's frozen-suite safety-gate evaluation and validation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

# Allow running directly (`python eval/run_eval.py ...`) without requiring editable install.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from olive_oil.config import load_config  # noqa: E402
from olive_oil.eval_suite import EvalRunOptions, run_eval_command  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_eval.py",
        description="Evaluate a candidate model against the immutable frozen validation suite.",
    )
    parser.add_argument("--config", dest="config_path", default=None, help="Path to olive-oil.toml")
    parser.add_argument(
        "--candidate",
        default=None,
        help="Candidate model tag/ref (overrides inference.model in config).",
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
        help="Directory for eval-report.json and eval-report.md (default: <data_dir>/logs).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Explicit output path for eval-report.json.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Explicit output path for Markdown report.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate suite schemas and verbatim quote grounding without calling the model.",
    )
    parser.add_argument(
        "--require-public-coverage",
        action="store_true",
        help="Require all 5 canonical hold reasons, prompt-injection holds, and hard negatives.",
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


if __name__ == "__main__":
    raise SystemExit(main())
