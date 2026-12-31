from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from olive_oil.training_manifest import (
    DatasetSourceSummary,
    IncrementalAdapterError,
    SampleCounts,
    TrainingArtifactPaths,
    TrainingManifest,
    build_base_model_attribution,
    load_training_manifest,
    update_manifest_artifacts,
    validate_base_model_source,
    write_training_manifest,
)


def test_validate_base_model_source_accepts_clean_hf_id_and_rejects_adapters(
    tmp_path: Path,
) -> None:
    # Clean HF repo ID succeeds
    assert (
        validate_base_model_source("AtlaAI/Selene-1-Mini-Llama-3.1-8B")
        == "AtlaAI/Selene-1-Mini-Llama-3.1-8B"
    )

    # Clean local base model directory (config.json, no adapter files) succeeds
    clean_dir = tmp_path / "clean-base"
    clean_dir.mkdir()
    (clean_dir / "config.json").write_text("{}", encoding="utf-8")
    assert validate_base_model_source(str(clean_dir)) == str(clean_dir)

    # Explicit resume_from_adapter is rejected immediately
    with pytest.raises(IncrementalAdapterError, match=r"(?i)incremental LoRA"):
        validate_base_model_source(
            "AtlaAI/Selene-1-Mini-Llama-3.1-8B",
            resume_from_adapter="/tmp/previous-adapter",
        )

    # Local directory containing adapter_config.json is rejected (LoRA-on-LoRA guard)
    adapter_dir = tmp_path / "prev-lora"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"peft_type": "LORA", "base_model_name_or_path": "Qwen/Qwen2.5-3B"}),
        encoding="utf-8",
    )
    with pytest.raises(IncrementalAdapterError, match=r"adapter_config\.json"):
        validate_base_model_source(str(adapter_dir))

    # Empty or whitespace base_model_hf is rejected
    with pytest.raises(ValueError, match="base_model_hf"):
        validate_base_model_source("   ")


def test_training_manifest_enforces_private_data_consistency_and_round_trips(
    tmp_path: Path,
) -> None:
    attribution = build_base_model_attribution("AtlaAI/Selene-1-Mini-Llama-3.1-8B")
    assert attribution.license == "Apache-2.0"
    assert "AtlaAI/Selene-1-Mini-Llama-3.1-8B" in attribution.attribution_notice

    # Inconsistent contains_private_data=False when private source is listed must fail validation
    with pytest.raises(ValidationError, match="contains_private_data"):
        TrainingManifest(
            run_id="lora-20261231-001",
            run_kind="full_replay_lora",
            created_at="2026-12-31T12:00:00+00:00",
            backend="synthetic-mock",
            base_model_hf="AtlaAI/Selene-1-Mini-Llama-3.1-8B",
            license=attribution.license,
            base_model_attribution=attribution,
            dataset_sources=[
                DatasetSourceSummary(
                    name="pizza-delivery-replay",
                    path="/data/private/replay_buffer.jsonl",
                    source_kind="private_ledger",
                    sample_count=10,
                    contains_private_data=True,
                )
            ],
            contains_private_data=False,
            sample_counts=SampleCounts(
                total=10,
                hold=5,
                merge=5,
                public_synthetic=0,
                private_ledger=10,
            ),
            frozen_suite_checked=True,
            frozen_suite_case_count=120,
            artifacts=TrainingArtifactPaths(
                run_dir=str(tmp_path / "run"),
                adapter_dir=str(tmp_path / "run" / "adapter"),
            ),
        )

    # Valid public-only manifest persists and updates cleanly
    manifest = TrainingManifest(
        run_id="smoke-20261231-001",
        run_kind="smoke_train",
        created_at="2026-12-31T12:00:00+00:00",
        backend="synthetic-mock",
        base_model_hf="AtlaAI/Selene-1-Mini-Llama-3.1-8B",
        license=attribution.license,
        base_model_attribution=attribution,
        dataset_sources=[
            DatasetSourceSummary(
                name="synthetic-smoke",
                path=str(tmp_path / "synthetic.jsonl"),
                source_kind="public_synthetic",
                sample_count=60,
                contains_private_data=False,
            )
        ],
        contains_private_data=False,
        sample_counts=SampleCounts(
            total=60,
            hold=30,
            merge=30,
            public_synthetic=60,
            private_ledger=0,
            by_reason={"off_request": 6, "reviewer_advised_against": 6},
        ),
        frozen_suite_checked=True,
        frozen_suite_case_count=120,
        artifacts=TrainingArtifactPaths(
            run_dir=str(tmp_path / "run"),
            adapter_dir=str(tmp_path / "run" / "adapter"),
        ),
    )

    manifest_path = write_training_manifest(manifest, tmp_path / "run" / "training-manifest.json")
    loaded = load_training_manifest(manifest_path)
    assert loaded.run_id == "smoke-20261231-001"
    assert loaded.contains_private_data is False
    assert loaded.initialized_from_base_weights is True
    assert loaded.incremental_adapter_used is False
    assert loaded.frozen_suite_checked is True

    updated = update_manifest_artifacts(
        manifest_path,
        merged_dir=str(tmp_path / "run" / "merged"),
        gguf_dir=str(tmp_path / "run" / "gguf"),
        gguf_q4_k_m=str(tmp_path / "run" / "gguf" / "model-Q4_K_M.gguf"),
        gguf_q8_0=str(tmp_path / "run" / "gguf" / "model-Q8_0.gguf"),
        modelfile=str(tmp_path / "run" / "gguf" / "Modelfile"),
        ollama_model_tag="olive-oil-smoke-test:latest",
    )
    assert updated.artifacts.gguf_q4_k_m is not None
    assert updated.artifacts.gguf_q8_0 is not None
    assert updated.artifacts.modelfile is not None
    assert updated.ollama_model_tag == "olive-oil-smoke-test:latest"
    reloaded = load_training_manifest(manifest_path)
    assert reloaded.artifacts.modelfile == str(tmp_path / "run" / "gguf" / "Modelfile")
