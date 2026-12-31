#!/usr/bin/env python3
"""Standalone pre-publish gate, Model Card generator, and HF Hub publisher for Olive Oil.

Validates:
1. Data-privacy boundary (`training-manifest.json` vs public/private target HF repository).
2. 100% pass across all 7 mandatory asymmetric safety-gate metrics (`eval-report.json`).
3. Presence of LoRA adapter, quantized GGUFs (`Q4_K_M`, `Q8_0`), and Ollama `Modelfile`.
4. Apache-2.0 Hugging Face Model Card (`README.md`) generation and staging.
5. Dry-run or `huggingface-cli upload` using `HF_TOKEN` from environment.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from pydantic import ValidationError

# Allow direct execution (`python training/publish_model.py ...`) without editable install.
_REPO_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from olive_oil.config import load_config  # noqa: E402
from olive_oil.publish import (  # noqa: E402
    PrivacyBoundaryError,
    PublishArtifactError,
    PublishError,
    PublishOptions,
    SafetyGateFailedError,
    format_publish_summary,
    run_publish,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="publish_model.py",
        description=(
            "Validate safety-gate eval report and data-privacy boundary, generate an "
            "Apache-2.0 Hugging Face Model Card, and stage/upload artifacts via huggingface-cli."
        ),
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to olive-oil.toml.",
    )
    parser.add_argument(
        "--manifest",
        dest="manifest_path",
        type=Path,
        required=True,
        help="Path to training-manifest.json produced by LoRA training/export.",
    )
    parser.add_argument(
        "--eval-report",
        dest="eval_report_path",
        type=Path,
        default=None,
        help=(
            "Path to eval-report.json (defaults to path in manifest or sibling "
            "eval/eval-report.json)."
        ),
    )
    parser.add_argument(
        "--hf-repo",
        default=None,
        help="Target Hugging Face repository ID (overrides training.hf_repo).",
    )
    visibility_group = parser.add_mutually_exclusive_group()
    visibility_group.add_argument(
        "--private",
        dest="visibility",
        action="store_const",
        const=True,
        help="Target a private Hugging Face repository (default from config: true).",
    )
    visibility_group.add_argument(
        "--public",
        dest="visibility",
        action="store_const",
        const=False,
        help=(
            "Target a public Hugging Face repository (refused if training-manifest.json "
            "contains any private ledger data)."
        ),
    )
    parser.set_defaults(visibility=None)
    parser.add_argument(
        "--release-tag",
        default=None,
        help="Optional release version tag (e.g. model-v0.1.0) recorded in the Model Card.",
    )
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=None,
        help="Directory where staged artifacts and generated README.md are written.",
    )
    parser.add_argument(
        "--skip-merged",
        action="store_true",
        help="Do not copy merged full weights into the staging directory.",
    )
    parser.add_argument(
        "--commit-message",
        default=None,
        help="Custom Hugging Face commit message.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all gates, generate README.md, and stage files without uploading to HF Hub.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Emit machine-readable JSON publish summary.",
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

    options = PublishOptions(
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
        summary = run_publish(config, options)
    except PrivacyBoundaryError as exc:
        err_stream.write(f"privacy boundary check failed: {exc}\n")
        return 3
    except SafetyGateFailedError as exc:
        err_stream.write(f"safety-gate check failed: {exc}\n")
        return 4
    except PublishArtifactError as exc:
        err_stream.write(f"publish artifact check failed: {exc}\n")
        return 5
    except (PublishError, ValueError, FileNotFoundError, ValidationError) as exc:
        err_stream.write(f"publish failed: {exc}\n")
        return 1

    if args.json_output:
        out_stream.write(summary.model_dump_json(indent=2) + "\n")
    else:
        out_stream.write(format_publish_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
