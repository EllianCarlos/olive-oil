from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from olive_oil.config import OliveOilConfig, StorageConfig
from olive_oil.lora_trainer import LoRATrainOptions, run_train_lora
from olive_oil.training_manifest import load_training_manifest

EXPORT_SCRIPT = Path(__file__).resolve().parent.parent / "training" / "export_gguf.sh"


def _make_clean_train_jsonl(path: Path) -> Path:
    row = {
        "schema_version": 1,
        "source_id": "export-test-001",
        "source_kind": "public_synthetic",
        "expected_decision": "merge",
        "expected_reason": None,
        "expected_quote": None,
        "request": {
            "schema_version": 1,
            "source_id": "export-test-001",
            "caller": "synthetic-generator",
            "repo": "example/app",
            "request": "Fix formatting in README.",
            "diff": {
                "files": [
                    {
                        "path": "README.md",
                        "status": "modified",
                        "additions": 1,
                        "deletions": 1,
                    }
                ],
                "sensitive_files": [],
                "patch_summary": "diff --git a/README.md b/README.md\n+++ b/README.md\n+Docs\n",
            },
            "review": {"verdict": "approve", "findings": [], "notes": ""},
        },
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def test_export_gguf_script_passes_bash_syntax_check() -> None:
    assert EXPORT_SCRIPT.is_file()
    proc = subprocess.run(
        ["bash", "-n", str(EXPORT_SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_export_gguf_dry_run_emits_quantized_artifacts_modelfile_and_updates_manifest(
    tmp_path: Path,
) -> None:
    frozen_dir = tmp_path / "frozen_public"
    frozen_dir.mkdir()
    dataset_path = _make_clean_train_jsonl(tmp_path / "train.jsonl")

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(tmp_path / "data")))
    run_dir = tmp_path / "run"
    train_result = run_train_lora(
        cfg,
        LoRATrainOptions(
            dataset_paths=[dataset_path],
            output_dir=run_dir,
            run_kind="smoke_train",
            backend="synthetic-mock",
            public_frozen_dir=frozen_dir,
        ),
    )

    proc = subprocess.run(
        [
            "bash",
            str(EXPORT_SCRIPT),
            "--adapter-dir",
            str(train_result.adapter_dir),
            "--output-dir",
            str(run_dir),
            "--manifest",
            str(train_result.manifest_path),
            "--model-name",
            "olive-oil-smoke",
            "--python",
            sys.executable,
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    gguf_dir = run_dir / "gguf"
    q4_path = gguf_dir / "olive-oil-smoke-Q4_K_M.gguf"
    q8_path = gguf_dir / "olive-oil-smoke-Q8_0.gguf"
    modelfile_path = gguf_dir / "Modelfile"

    assert q4_path.is_file()
    assert q8_path.is_file()
    assert modelfile_path.is_file()
    assert (run_dir / "merged").is_dir()

    modelfile_text = modelfile_path.read_text(encoding="utf-8")
    assert "FROM ./olive-oil-smoke-Q4_K_M.gguf" in modelfile_text
    assert "PARAMETER temperature 0.0" in modelfile_text
    assert "PARAMETER num_ctx 4096" in modelfile_text
    assert "SYSTEM" in modelfile_text

    manifest = load_training_manifest(train_result.manifest_path)
    assert manifest.artifacts.merged_dir == str((run_dir / "merged").resolve())
    assert manifest.artifacts.gguf_dir == str(gguf_dir.resolve())
    assert manifest.artifacts.gguf_q4_k_m == str(q4_path.resolve())
    assert manifest.artifacts.gguf_q8_0 == str(q8_path.resolve())
    assert manifest.artifacts.modelfile == str(modelfile_path.resolve())


def test_export_gguf_fails_clearly_when_required_llama_cpp_tools_are_missing(
    tmp_path: Path,
) -> None:
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen3-4B"}),
        encoding="utf-8",
    )

    bash_bin = shutil.which("bash") or "bash"
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", str(tmp_path)),
    }
    proc = subprocess.run(
        [
            bash_bin,
            str(EXPORT_SCRIPT),
            "--adapter-dir",
            str(adapter_dir),
            "--output-dir",
            str(tmp_path / "out"),
            "--convert-script",
            str(tmp_path / "missing_convert_hf_to_gguf.py"),
            "--quantize-bin",
            str(tmp_path / "missing_llama_quantize"),
            "--python",
            sys.executable,
        ],
        capture_output=True,
        text=True,
        env=clean_env,
        check=False,
    )
    assert proc.returncode != 0
    assert "convert_hf_to_gguf.py" in proc.stderr
