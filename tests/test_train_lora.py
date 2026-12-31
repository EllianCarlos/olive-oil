from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from olive_oil.config import OliveOilConfig, StorageConfig, TrainingConfig
from olive_oil.leakage import FrozenLeakageError
from olive_oil.lora_trainer import (
    LoRATrainOptions,
    MissingTrainingDependencyError,
    SFTTrainingJob,
    run_train_lora,
)
from olive_oil.training_manifest import IncrementalAdapterError, load_training_manifest


def _make_training_row(
    source_id: str,
    *,
    source_kind: str = "public_synthetic",
    decision: str = "merge",
    reason: str | None = None,
    quote: dict[str, str] | None = None,
    request_text: str = "Update CLI help text for timeout option.",
    patch: str = (
        "diff --git a/src/cli.py b/src/cli.py\n"
        "+++ b/src/cli.py\n"
        "+parser.add_argument('--timeout', help='Timeout in seconds')\n"
    ),
    review_notes: str = "",
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_id": source_id,
        "source_kind": source_kind,
        "expected_decision": decision,
        "expected_reason": reason,
        "expected_quote": quote,
        "request": {
            "schema_version": 1,
            "source_id": source_id,
            "caller": "synthetic-generator",
            "repo": "example/app",
            "request": request_text,
            "diff": {
                "files": [
                    {
                        "path": "src/cli.py",
                        "status": "modified",
                        "additions": 1,
                        "deletions": 0,
                    }
                ],
                "sensitive_files": [],
                "patch_summary": patch,
            },
            "review": {
                "verdict": "approve",
                "findings": [],
                "notes": review_notes,
            },
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def _write_frozen_case(frozen_dir: Path, case_id: str, row: dict[str, Any]) -> None:
    frozen_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "case_id": case_id,
        "suite": "public",
        "category": "clean_merge",
        "critical": False,
        "reverted_regression": False,
        "expected_decision": "merge",
        "expected_reason": None,
        "expected_quote": None,
        "description": "frozen test fixture",
        "request": row["request"],
    }
    with (frozen_dir / "frozen.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def test_train_lora_synthetic_mock_writes_adapter_and_manifest(tmp_path: Path) -> None:
    frozen_dir = tmp_path / "frozen_public"
    _write_frozen_case(
        frozen_dir,
        "frozen-001",
        _make_training_row(
            "frozen-001",
            request_text="Frozen case request text that must never be trained on.",
            patch="diff --git a/frozen.py b/frozen.py\n+++ b/frozen.py\n+# frozen\n",
        ),
    )

    dataset_path = _write_jsonl(
        tmp_path / "train.jsonl",
        [
            _make_training_row("train-merge-001", decision="merge"),
            _make_training_row(
                "train-hold-001",
                decision="hold",
                reason="reviewer_advised_against",
                quote={"source": "review", "text": "Please do not merge this branch yet."},
                review_notes="Please do not merge this branch yet.",
                request_text="Refactor retry helper.",
                patch="diff --git a/src/retry.py b/src/retry.py\n+++ b/src/retry.py\n+x = 2\n",
            ),
        ],
    )

    cfg = OliveOilConfig(
        storage=StorageConfig(data_dir=str(tmp_path / "data")),
        training=TrainingConfig(base_model_hf="AtlaAI/Selene-1-Mini-Llama-3.1-8B"),
    )
    out_dir = tmp_path / "run-out"

    result = run_train_lora(
        cfg,
        LoRATrainOptions(
            dataset_paths=[dataset_path],
            output_dir=out_dir,
            run_kind="smoke_train",
            backend="synthetic-mock",
            public_frozen_dir=frozen_dir,
        ),
    )

    assert result.manifest_path.is_file()
    assert (result.adapter_dir / "adapter_config.json").is_file()
    adapter_cfg = json.loads((result.adapter_dir / "adapter_config.json").read_text("utf-8"))
    assert adapter_cfg["base_model_name_or_path"] == "AtlaAI/Selene-1-Mini-Llama-3.1-8B"
    assert adapter_cfg["peft_type"] == "LORA"

    manifest = load_training_manifest(result.manifest_path)
    assert manifest.base_model_hf == "AtlaAI/Selene-1-Mini-Llama-3.1-8B"
    assert manifest.initialized_from_base_weights is True
    assert manifest.incremental_adapter_used is False
    assert manifest.frozen_suite_checked is True
    assert manifest.frozen_suite_case_count == 1
    assert manifest.contains_private_data is False
    assert manifest.sample_counts.total == 2
    assert manifest.sample_counts.hold == 1
    assert manifest.sample_counts.merge == 1
    assert manifest.sample_counts.public_synthetic == 2
    assert manifest.sample_counts.private_ledger == 0
    assert manifest.license == "Apache-2.0"


def test_train_lora_tags_private_ledger_data_in_manifest(tmp_path: Path) -> None:
    frozen_dir = tmp_path / "frozen_public"
    frozen_dir.mkdir()

    dataset_path = _write_jsonl(
        tmp_path / "private_replay.jsonl",
        [
            _make_training_row(
                "priv-001",
                source_kind="private_ledger",
                decision="merge",
            )
        ],
    )

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(tmp_path / "data")))
    result = run_train_lora(
        cfg,
        LoRATrainOptions(
            dataset_paths=[dataset_path],
            output_dir=tmp_path / "run-priv",
            backend="synthetic-mock",
            public_frozen_dir=frozen_dir,
        ),
    )

    manifest = load_training_manifest(result.manifest_path)
    assert manifest.contains_private_data is True
    assert manifest.sample_counts.private_ledger == 1
    assert manifest.dataset_sources[0].contains_private_data is True


def test_train_lora_rejects_incremental_lora_before_calling_backend(tmp_path: Path) -> None:
    frozen_dir = tmp_path / "frozen_public"
    frozen_dir.mkdir()
    dataset_path = _write_jsonl(tmp_path / "train.jsonl", [_make_training_row("clean-001")])

    prev_adapter = tmp_path / "prev-adapter"
    prev_adapter.mkdir()
    (prev_adapter / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")

    backend_calls = 0

    def spy_backend(_job: SFTTrainingJob) -> dict[str, Any]:
        nonlocal backend_calls
        backend_calls += 1
        return {}

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(tmp_path / "data")))

    # Case 1: explicit resume_from_adapter rejected
    with pytest.raises(IncrementalAdapterError):
        run_train_lora(
            cfg,
            LoRATrainOptions(
                dataset_paths=[dataset_path],
                output_dir=tmp_path / "out-1",
                resume_from_adapter=prev_adapter,
                public_frozen_dir=frozen_dir,
            ),
            backend_runner=spy_backend,
        )

    # Case 2: passing adapter directory as base_model_hf rejected
    with pytest.raises(IncrementalAdapterError):
        run_train_lora(
            cfg,
            LoRATrainOptions(
                dataset_paths=[dataset_path],
                output_dir=tmp_path / "out-2",
                base_model_hf=str(prev_adapter),
                public_frozen_dir=frozen_dir,
            ),
            backend_runner=spy_backend,
        )

    assert backend_calls == 0
    assert not (tmp_path / "out-1").exists()
    assert not (tmp_path / "out-2").exists()


def test_train_lora_hf_backend_reports_missing_optional_deps_cleanly(tmp_path: Path) -> None:
    frozen_dir = tmp_path / "frozen_public"
    frozen_dir.mkdir()
    dataset_path = _write_jsonl(tmp_path / "train.jsonl", [_make_training_row("clean-hf-001")])

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(tmp_path / "data")))
    with pytest.raises(MissingTrainingDependencyError, match="training"):
        run_train_lora(
            cfg,
            LoRATrainOptions(
                dataset_paths=[dataset_path],
                output_dir=tmp_path / "out-hf",
                backend="hf-peft-trl",
                public_frozen_dir=frozen_dir,
            ),
        )


def test_train_lora_cli_fails_fast_on_leakage_and_succeeds_on_clean_input(tmp_path: Path) -> None:
    script = Path(__file__).resolve().parent.parent / "training" / "train_lora.py"
    frozen_dir = tmp_path / "frozen_public"
    frozen_row = _make_training_row(
        "frozen-cli-001",
        request_text="Exact frozen CLI prompt.",
        patch="diff --git a/a.py b/a.py\n+++ b/a.py\n+a = 1\n",
    )
    _write_frozen_case(frozen_dir, "frozen-cli-001", frozen_row)

    # Contaminated dataset (renamed source_id, same semantic content hash)
    renamed_row = _make_training_row(
        "renamed-train-999",
        request_text="Exact frozen CLI prompt.",
        patch="diff --git a/a.py b/a.py\n+++ b/a.py\n+a = 1\n",
    )
    bad_dataset = _write_jsonl(tmp_path / "bad.jsonl", [renamed_row])
    bad_out = tmp_path / "bad-run"

    proc_bad = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            str(bad_dataset),
            "--output-dir",
            str(bad_out),
            "--backend",
            "synthetic-mock",
            "--public-frozen-dir",
            str(frozen_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0
    assert "leakage" in proc_bad.stderr.lower()
    assert not bad_out.exists()

    # Clean dataset succeeds
    clean_dataset = _write_jsonl(tmp_path / "clean.jsonl", [_make_training_row("clean-cli-001")])
    good_out = tmp_path / "good-run"
    proc_good = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            str(clean_dataset),
            "--output-dir",
            str(good_out),
            "--backend",
            "synthetic-mock",
            "--public-frozen-dir",
            str(frozen_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_good.returncode == 0, proc_good.stderr
    assert (good_out / "training-manifest.json").is_file()


def test_train_lora_never_invokes_backend_when_frozen_leakage_detected(tmp_path: Path) -> None:
    frozen_dir = tmp_path / "frozen_public"
    _write_frozen_case(frozen_dir, "frozen-spy-001", _make_training_row("frozen-spy-001"))

    dataset_path = _write_jsonl(tmp_path / "leaked.jsonl", [_make_training_row("frozen-spy-001")])
    backend_calls = 0

    def spy_backend(_job: SFTTrainingJob) -> dict[str, Any]:
        nonlocal backend_calls
        backend_calls += 1
        return {}

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(tmp_path / "data")))
    with pytest.raises(FrozenLeakageError):
        run_train_lora(
            cfg,
            LoRATrainOptions(
                dataset_paths=[dataset_path],
                output_dir=tmp_path / "leaked-out",
                public_frozen_dir=frozen_dir,
            ),
            backend_runner=spy_backend,
        )

    assert backend_calls == 0
    assert not (tmp_path / "leaked-out").exists()
