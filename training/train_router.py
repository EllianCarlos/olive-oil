#!/usr/bin/env python3
"""Standalone CPU early-exit router trainer (`training/train_router.py`) for Olive Oil.

Enforces ``assert_no_frozen_leakage`` before fitting or saving any model, trains a
lightweight pure-Python L2-regularized logistic classifier over diff statistics +
lexical/embedding features, and optionally verifies 0 missed holds across the frozen
validation suite and shadow history (``shadow.jsonl``).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

# Allow running directly (`python training/train_router.py ...`) without editable install.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from olive_oil.config import load_config  # noqa: E402
from olive_oil.eval_suite import load_frozen_suite  # noqa: E402
from olive_oil.leakage import FrozenLeakageError  # noqa: E402
from olive_oil.router import (  # noqa: E402
    EARLY_EXIT_MODEL_TAG,
    EarlyExitRouter,
    evaluate_early_exit_router,
    format_router_eval_report,
    load_router_training_samples,
    train_router_model,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="train_router.py",
        description=(
            "Train a lightweight CPU early-exit cascade router model with mandatory "
            "frozen-suite leakage protection and optional zero-missed-hold verification."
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
        help="Path to a labeled JSONL/JSON training dataset (repeatable).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path for the trained router JSON model.",
    )
    parser.add_argument(
        "--model-name",
        default=EARLY_EXIT_MODEL_TAG,
        help=f"Model tag recorded in early-exit responses (default: {EARLY_EXIT_MODEL_TAG}).",
    )
    parser.add_argument(
        "--public-frozen-dir",
        type=Path,
        default=None,
        help="Override public frozen validation directory for leakage check / eval.",
    )
    parser.add_argument(
        "--private-frozen-dir",
        type=Path,
        default=None,
        help="Override private frozen regression directory for leakage check / eval.",
    )
    parser.add_argument(
        "--hold-weight",
        type=float,
        default=8.0,
        help="Asymmetric class weight for hold examples (default: 8.0).",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=0.005,
        help="L2 regularization strength (default: 0.005).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=400,
        help="Number of batch gradient descent epochs (default: 400).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.25,
        help="Optimizer learning rate (default: 0.25).",
    )
    parser.add_argument(
        "--evaluate-frozen",
        action="store_true",
        help=(
            "Evaluate the trained router across the frozen validation suite (and optional "
            "--shadow-log) and exit non-zero if any hold is missed or latency >= 150 ms."
        ),
    )
    parser.add_argument(
        "--suite",
        default="frozen",
        help="Frozen suite to verify when --evaluate-frozen is set (default: frozen).",
    )
    parser.add_argument(
        "--shadow-log",
        type=Path,
        default=None,
        help="Optional shadow.jsonl path to include in --evaluate-frozen verification.",
    )
    parser.add_argument(
        "--max-hold-probability",
        type=float,
        default=None,
        help="Early-exit P(hold) threshold for evaluation (default: config value 0.02).",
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

    try:
        samples = load_router_training_samples(args.datasets)
        model = train_router_model(
            samples,
            config=config,
            output_path=args.output,
            model_name=args.model_name,
            hold_weight=args.hold_weight,
            l2=args.l2,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            public_frozen_dir=args.public_frozen_dir,
            private_frozen_dir=args.private_frozen_dir,
        )
    except FrozenLeakageError as exc:
        err_stream.write(f"frozen leakage guard failed: {exc}\n")
        return 3
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        err_stream.write(f"router training error: {exc}\n")
        return 2

    out_stream.write(
        f"Early-exit router training complete\n"
        f"- model_name: {model.model_name}\n"
        f"- samples: {model.training_sample_count}\n"
        f"- output: {args.output}\n"
    )

    if args.evaluate_frozen:
        try:
            cases = load_frozen_suite(
                public_dir=args.public_frozen_dir,
                private_dir=args.private_frozen_dir,
                config=config,
                suite=args.suite,
            )
        except (FileNotFoundError, ValueError) as exc:
            err_stream.write(f"error loading frozen suite: {exc}\n")
            return 2

        report = evaluate_early_exit_router(
            EarlyExitRouter(model),
            config,
            frozen_cases=cases,
            shadow_log_path=args.shadow_log,
            max_hold_probability=args.max_hold_probability,
        )
        out_stream.write("\n" + format_router_eval_report(report))
        if not report.passed:
            err_stream.write(
                "early-exit router failed safety gate: must achieve 0 missed holds and "
                "<150 ms clean-merge latency before enabling.\n"
            )
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
