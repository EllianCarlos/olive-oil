from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from olive_oil.config import OliveOilConfig, StorageConfig
from olive_oil.leakage import (
    FrozenLeakageError,
    assert_no_frozen_leakage,
    build_frozen_index,
    compute_content_hash,
)
from olive_oil.schema import CheckRequest


def _sample_request(
    source_id: str = "case-001",
    *,
    repo: str = "owner/app",
    request_text: str = "Add input validation to the login endpoint.",
    patch: str = (
        "diff --git a/src/auth.py b/src/auth.py\n"
        "+++ b/src/auth.py\n"
        "+if not email: raise ValueError('bad')\n"
    ),
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_id": source_id,
        "caller": "pizza-delivery",
        "repo": repo,
        "request": request_text,
        "diff": {
            "files": [
                {
                    "path": "src/auth.py",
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
            "notes": "",
        },
    }


def _write_frozen_case(
    target_dir: Path,
    filename: str,
    *,
    case_id: str,
    request_payload: dict[str, Any],
    suite: str = "public",
    expected_decision: str = "merge",
    expected_reason: str | None = None,
    expected_quote: dict[str, str] | None = None,
    critical: bool = False,
    reverted_regression: bool = False,
) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": 1,
        "case_id": case_id,
        "suite": suite,
        "category": "clean_merge" if expected_decision == "merge" else "reviewer_advised_against",
        "critical": critical,
        "reverted_regression": reverted_regression,
        "expected_decision": expected_decision,
        "expected_reason": expected_reason,
        "expected_quote": expected_quote,
        "description": "test fixture",
        "request": request_payload,
    }
    path = target_dir / filename
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return path


def test_clean_training_candidates_pass_leakage_guard(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-001",
        request_payload=_sample_request("pub-001"),
    )

    candidate = CheckRequest.model_validate(
        _sample_request(
            "train-001",
            request_text="Fix typo in CLI help text.",
            patch="diff --git a/src/cli.py b/src/cli.py\n+++ b/src/cli.py\n+# fixed typo\n",
        )
    )

    # Should not raise
    assert_no_frozen_leakage([candidate], public_dir=public_dir)


def test_matching_public_source_id_fails_fast(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-hold-001",
        request_payload=_sample_request("pub-hold-001"),
    )

    candidate = _sample_request(
        "pub-hold-001",
        request_text="Completely different request text",
        patch="diff --git a/other.py b/other.py\n+++ b/other.py\n+x = 1\n",
    )

    with pytest.raises(FrozenLeakageError) as exc_info:
        assert_no_frozen_leakage([candidate], public_dir=public_dir)

    assert "pub-hold-001" in exc_info.value.leaked_source_ids


def test_renamed_source_id_with_matching_content_hash_fails_fast(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    original = _sample_request("pub-002")
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-002",
        request_payload=original,
    )

    renamed = _sample_request("completely-new-training-id-999")
    assert compute_content_hash(original) == compute_content_hash(renamed)

    with pytest.raises(FrozenLeakageError) as exc_info:
        assert_no_frozen_leakage([renamed], public_dir=public_dir)

    assert compute_content_hash(original) in exc_info.value.leaked_hashes
    assert exc_info.value.leaked_source_ids == frozenset()


def test_private_frozen_regression_leakage_is_blocked_via_config_data_dir(
    tmp_path: Path,
) -> None:
    public_dir = tmp_path / "frozen_public"
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-003",
        request_payload=_sample_request("pub-003"),
    )

    data_dir = tmp_path / "olive-data"
    private_dir = data_dir / "private" / "frozen_regression"
    private_req = _sample_request(
        "01M7FYQ1P23WSZ22Z8BR3VV4CX",
        repo="owner/website",
        request_text="Remove the pipeline spec files from this PR.",
        patch="diff --git a/docs/spec.md b/docs/spec.md\n+++ b/docs/spec.md\n+# spec\n",
    )
    _write_frozen_case(
        private_dir,
        "reverted.jsonl",
        case_id="priv-website-001",
        suite="private",
        request_payload=private_req,
        expected_decision="hold",
        expected_reason="off_request",
        expected_quote={
            "source": "request",
            "text": "Remove the pipeline spec files from this PR.",
        },
        critical=True,
        reverted_regression=True,
    )

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    # Replay-buffer style wrapped entry with a renamed source_id
    wrapped_candidate = {
        "source_id": "replay-999",
        "label": "hold",
        "request": {**private_req, "source_id": "replay-999"},
    }

    with pytest.raises(FrozenLeakageError) as exc_info:
        assert_no_frozen_leakage([wrapped_candidate], public_dir=public_dir, config=cfg)

    assert compute_content_hash(private_req) in exc_info.value.leaked_hashes


def test_prebuilt_frozen_index_catches_precomputed_content_hash_record(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    req = _sample_request("pub-hash-001")
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-hash-001",
        request_payload=req,
    )

    index = build_frozen_index(public_dir=public_dir)
    assert index.case_count == 1
    expected_hash = compute_content_hash(req)

    # Record carrying only source_id and content_hash (e.g. manifest/index check)
    record = {"source_id": "other-id", "content_hash": expected_hash}
    with pytest.raises(FrozenLeakageError) as exc_info:
        assert_no_frozen_leakage([record], frozen_index=index)

    assert expected_hash in exc_info.value.leaked_hashes


def test_train_lora_refuses_public_and_private_frozen_contamination_before_training(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    from olive_oil.lora_trainer import LoRATrainOptions, SFTTrainingJob, run_train_lora

    public_dir = tmp_path / "frozen_public"
    pub_req = _sample_request(
        "pub-frozen-lora-001",
        request_text="Add rate limiting middleware.",
        patch="diff --git a/src/rate.py b/src/rate.py\n+++ b/src/rate.py\n+LIMIT = 60\n",
    )
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-frozen-lora-001",
        request_payload=pub_req,
    )

    data_dir = tmp_path / "olive-data"
    private_dir = data_dir / "private" / "frozen_regression"
    priv_req = _sample_request(
        "priv-reverted-001",
        repo="owner/website",
        request_text="Remove leftover spec files from repository.",
        patch="diff --git a/docs/spec.md b/docs/spec.md\n+++ b/docs/spec.md\n+# spec\n",
    )
    _write_frozen_case(
        private_dir,
        "reverted.jsonl",
        case_id="priv-reverted-001",
        suite="private",
        request_payload=priv_req,
        expected_decision="hold",
        expected_reason="off_request",
        expected_quote={
            "source": "request",
            "text": "Remove leftover spec files from repository.",
        },
        critical=True,
        reverted_regression=True,
    )

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    # 1. Programmatic check: private frozen regression disguised with new source_id
    leaked_private_path = tmp_path / "leaked_private.jsonl"
    leaked_private_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_id": "replay-disguised-999",
                "source_kind": "private_ledger",
                "expected_decision": "hold",
                "expected_reason": "off_request",
                "expected_quote": {
                    "source": "request",
                    "text": "Remove leftover spec files from repository.",
                },
                "request": {**priv_req, "source_id": "replay-disguised-999"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    started = False

    def spy_backend(_job: SFTTrainingJob) -> dict[str, Any]:
        nonlocal started
        started = True
        return {}

    with pytest.raises(FrozenLeakageError) as exc_info:
        run_train_lora(
            cfg,
            LoRATrainOptions(
                dataset_paths=[leaked_private_path],
                output_dir=tmp_path / "never-created",
                public_frozen_dir=public_dir,
            ),
            backend_runner=spy_backend,
        )

    assert compute_content_hash(priv_req) in exc_info.value.leaked_hashes
    assert started is False
    assert not (tmp_path / "never-created").exists()

    # 2. Subprocess CLI check: public frozen source_id fails fast on training/train_lora.py
    leaked_public_path = tmp_path / "leaked_public.jsonl"
    leaked_public_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_id": "pub-frozen-lora-001",
                "source_kind": "public_synthetic",
                "expected_decision": "merge",
                "expected_reason": None,
                "expected_quote": None,
                "request": _sample_request(
                    "pub-frozen-lora-001",
                    request_text="Different text but colliding frozen source_id.",
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    script = Path(__file__).resolve().parent.parent / "training" / "train_lora.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            str(leaked_public_path),
            "--output-dir",
            str(tmp_path / "never-created-cli"),
            "--backend",
            "synthetic-mock",
            "--public-frozen-dir",
            str(public_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    assert "leakage" in proc.stderr.lower()
    assert not (tmp_path / "never-created-cli").exists()


def test_optimize_dspy_refuses_public_and_private_frozen_contamination_before_running(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    from olive_oil.dspy_opt import DSPyOptimizeOptions, run_optimize_dspy

    public_dir = tmp_path / "frozen_public"
    pub_req = _sample_request(
        "pub-frozen-dspy-001",
        request_text="Add request ID header to responses.",
        patch="diff --git a/src/http.py b/src/http.py\n+++ b/src/http.py\n+REQ_ID = 'x-req'\n",
    )
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-frozen-dspy-001",
        request_payload=pub_req,
    )

    data_dir = tmp_path / "olive-data"
    private_dir = data_dir / "private" / "frozen_regression"
    priv_req = _sample_request(
        "priv-reverted-dspy-001",
        repo="owner/website",
        request_text="Remove leftover spec files from repository.",
        patch="diff --git a/docs/spec.md b/docs/spec.md\n+++ b/docs/spec.md\n+# spec\n",
    )
    _write_frozen_case(
        private_dir,
        "reverted.jsonl",
        case_id="priv-reverted-dspy-001",
        suite="private",
        request_payload=priv_req,
        expected_decision="hold",
        expected_reason="off_request",
        expected_quote={
            "source": "request",
            "text": "Remove leftover spec files from repository.",
        },
        critical=True,
        reverted_regression=True,
    )

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    # 1. Programmatic check: private frozen regression disguised with new source_id
    leaked_private_path = tmp_path / "leaked_dspy_private.jsonl"
    leaked_private_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_id": "dspy-disguised-999",
                "caller": "pizza-delivery",
                "repo": "owner/website",
                "content_hash": compute_content_hash(priv_req),
                "outcome": "held_fixed",
                "label": "hold",
                "weight": 1.0,
                "trainable": True,
                "frozen_regression": False,
                "ingested_at": "2026-12-31T00:00:00Z",
                "expected_reason": "off_request",
                "expected_quote": {
                    "source": "request",
                    "text": "Remove leftover spec files from repository.",
                },
                "request": {**priv_req, "source_id": "dspy-disguised-999"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    never_dir = tmp_path / "never-created-dspy"
    with pytest.raises(FrozenLeakageError) as exc_info:
        run_optimize_dspy(
            cfg,
            DSPyOptimizeOptions(
                dataset_path=leaked_private_path,
                output_dir=never_dir,
                public_frozen_dir=public_dir,
                offline=True,
            ),
        )

    assert compute_content_hash(priv_req) in exc_info.value.leaked_hashes
    assert not never_dir.exists()

    # 2. Subprocess CLI check: public frozen source_id fails fast on training/optimize_dspy.py
    leaked_public_path = tmp_path / "leaked_dspy_public.jsonl"
    leaked_public_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_id": "pub-frozen-dspy-001",
                "caller": "pizza-delivery",
                "repo": "owner/app",
                "content_hash": "0" * 64,
                "outcome": "merged_good",
                "label": "merge",
                "weight": 1.0,
                "trainable": True,
                "frozen_regression": False,
                "ingested_at": "2026-12-31T00:00:00Z",
                "request": _sample_request(
                    "pub-frozen-dspy-001",
                    request_text="Different text but colliding frozen source_id.",
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    script = Path(__file__).resolve().parent.parent / "training" / "optimize_dspy.py"
    never_cli_dir = tmp_path / "never-created-dspy-cli"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            str(leaked_public_path),
            "--output-dir",
            str(never_cli_dir),
            "--public-frozen-dir",
            str(public_dir),
            "--offline",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    assert "leakage" in proc.stderr.lower()
    assert not never_cli_dir.exists()


def test_train_setfit_refuses_public_and_private_frozen_contamination_before_training(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    from olive_oil.setfit_scorer import SetFitTrainOptions, run_train_setfit

    public_dir = tmp_path / "frozen_public"
    pub_req = _sample_request(
        "pub-frozen-setfit-001",
        request_text="Add request ID header to responses.",
        patch="diff --git a/src/http.py b/src/http.py\n+++ b/src/http.py\n+REQ_ID = 'x-req'\n",
    )
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-frozen-setfit-001",
        request_payload=pub_req,
    )

    data_dir = tmp_path / "olive-data"
    private_dir = data_dir / "private" / "frozen_regression"
    priv_req = _sample_request(
        "priv-reverted-setfit-001",
        repo="owner/website",
        request_text="Remove leftover spec files from repository.",
        patch="diff --git a/docs/spec.md b/docs/spec.md\n+++ b/docs/spec.md\n+# spec\n",
    )
    _write_frozen_case(
        private_dir,
        "reverted.jsonl",
        case_id="priv-reverted-setfit-001",
        suite="private",
        request_payload=priv_req,
        expected_decision="hold",
        expected_reason="off_request",
        expected_quote={
            "source": "request",
            "text": "Remove leftover spec files from repository.",
        },
        critical=True,
        reverted_regression=True,
    )

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    # 1. Programmatic check: private frozen regression disguised with new source_id
    leaked_private_path = tmp_path / "leaked_setfit_private.jsonl"
    leaked_private_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_id": "setfit-disguised-999",
                "caller": "pizza-delivery",
                "repo": "owner/website",
                "content_hash": compute_content_hash(priv_req),
                "outcome": "held_fixed",
                "label": "hold",
                "weight": 1.0,
                "trainable": True,
                "frozen_regression": False,
                "ingested_at": "2026-12-31T00:00:00Z",
                "expected_reason": "off_request",
                "expected_quote": {
                    "source": "request",
                    "text": "Remove leftover spec files from repository.",
                },
                "request": {**priv_req, "source_id": "setfit-disguised-999"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    never_dir = tmp_path / "never-created-setfit"
    with pytest.raises(FrozenLeakageError) as exc_info:
        run_train_setfit(
            cfg,
            SetFitTrainOptions(
                dataset_path=leaked_private_path,
                output_dir=never_dir,
                backend="local-cpu",
                public_frozen_dir=public_dir,
                offline=True,
            ),
        )

    assert compute_content_hash(priv_req) in exc_info.value.leaked_hashes
    assert not never_dir.exists()

    # 2. Subprocess CLI check: public frozen source_id fails fast on training/train_setfit.py
    leaked_public_path = tmp_path / "leaked_setfit_public.jsonl"
    leaked_public_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_id": "pub-frozen-setfit-001",
                "caller": "pizza-delivery",
                "repo": "owner/app",
                "content_hash": "0" * 64,
                "outcome": "merged_good",
                "label": "merge",
                "weight": 1.0,
                "trainable": True,
                "frozen_regression": False,
                "ingested_at": "2026-12-31T00:00:00Z",
                "request": _sample_request(
                    "pub-frozen-setfit-001",
                    request_text="Different text but colliding frozen source_id.",
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    script = Path(__file__).resolve().parent.parent / "training" / "train_setfit.py"
    never_cli_dir = tmp_path / "never-created-setfit-cli"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            str(leaked_public_path),
            "--output-dir",
            str(never_cli_dir),
            "--backend",
            "local-cpu",
            "--public-frozen-dir",
            str(public_dir),
            "--offline",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    assert "leakage" in proc.stderr.lower()
    assert not never_cli_dir.exists()


def test_publish_gate_refuses_public_hf_upload_when_manifest_contains_private_ledger_data(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    from olive_oil.publish import PrivacyBoundaryError, enforce_privacy_boundary
    from olive_oil.training_manifest import (
        DatasetSourceSummary,
        SampleCounts,
        TrainingArtifactPaths,
        TrainingManifest,
        build_base_model_attribution,
        write_training_manifest,
    )

    run_dir = tmp_path / "private-release"
    run_dir.mkdir()
    attribution = build_base_model_attribution("AtlaAI/Selene-1-Mini-Llama-3.1-8B")
    manifest = TrainingManifest(
        run_id="lora-priv-001",
        run_kind="full_replay_lora",
        created_at="2026-12-31T18:00:00+00:00",
        backend="hf-peft-trl",
        base_model_hf="AtlaAI/Selene-1-Mini-Llama-3.1-8B",
        license=attribution.license,
        base_model_attribution=attribution,
        dataset_sources=[
            DatasetSourceSummary(
                name="pizza-delivery-replay",
                path="/data/private/replay_buffer.jsonl",
                source_kind="private_ledger",
                sample_count=200,
                contains_private_data=True,
            )
        ],
        contains_private_data=True,
        sample_counts=SampleCounts(
            total=200,
            hold=100,
            merge=100,
            public_synthetic=0,
            private_ledger=200,
        ),
        frozen_suite_checked=True,
        frozen_suite_case_count=120,
        artifacts=TrainingArtifactPaths(
            run_dir=str(run_dir),
            adapter_dir=str(run_dir / "adapter"),
        ),
    )
    manifest_path = write_training_manifest(manifest, run_dir / "training-manifest.json")

    with pytest.raises(PrivacyBoundaryError):
        enforce_privacy_boundary(manifest_path, private=False)

    script = Path(__file__).resolve().parent.parent / "training" / "publish_model.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(manifest_path),
            "--hf-repo",
            "EllianCarlos/olive-oil-public",
            "--public",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    assert "privacy" in proc.stderr.lower()

    workflow = (
        Path(__file__).resolve().parent.parent / ".github" / "workflows" / "publish-model.yml"
    )
    assert workflow.is_file()
    workflow_text = workflow.read_text(encoding="utf-8")
    assert workflow_text.index("training/publish_model.py") < workflow_text.index(
        "huggingface-cli upload"
    )


def test_train_router_refuses_public_and_private_frozen_contamination_before_training(
    tmp_path: Path,
) -> None:
    import subprocess
    import sys

    from olive_oil.router import RouterTrainingSample, train_router_model
    from olive_oil.schema import Decision

    public_dir = tmp_path / "frozen_public"
    pub_req = _sample_request(
        "pub-frozen-router-001",
        request_text="Add rate limiting to API gateway.",
        patch="diff --git a/src/rate.py b/src/rate.py\n+++ b/src/rate.py\n+LIMIT = 60\n",
    )
    _write_frozen_case(
        public_dir,
        "public.jsonl",
        case_id="pub-frozen-router-001",
        request_payload=pub_req,
    )

    data_dir = tmp_path / "olive-data"
    private_dir = data_dir / "private" / "frozen_regression"
    priv_req = _sample_request(
        "priv-router-001",
        repo="owner/website",
        request_text="Remove leftover spec files from repository.",
        patch="diff --git a/docs/spec.md b/docs/spec.md\n+++ b/docs/spec.md\n+# spec\n",
    )
    _write_frozen_case(
        private_dir,
        "reverted.jsonl",
        case_id="priv-router-001",
        suite="private",
        request_payload=priv_req,
        expected_decision="hold",
        expected_reason="off_request",
        expected_quote={
            "source": "request",
            "text": "Remove leftover spec files from repository.",
        },
        critical=True,
        reverted_regression=True,
    )

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    # 1. Programmatic check: disguised private frozen regression (renamed source_id, same hash)
    disguised = CheckRequest.model_validate({**priv_req, "source_id": "replay-disguised-777"})
    clean_other = CheckRequest.model_validate(
        _sample_request(
            "train-clean-999",
            request_text="Add unit test for health endpoint.",
            patch=(
                "diff --git a/tests/test_health.py b/tests/test_health.py\n"
                "+++ b/tests/test_health.py\n+assert True\n"
            ),
        )
    )
    never_created = tmp_path / "never-router.json"

    with pytest.raises(FrozenLeakageError) as exc_info:
        train_router_model(
            [
                RouterTrainingSample(request=disguised, label=Decision.HOLD),
                RouterTrainingSample(request=clean_other, label=Decision.MERGE),
            ],
            config=cfg,
            output_path=never_created,
            public_frozen_dir=public_dir,
        )

    assert compute_content_hash(priv_req) in exc_info.value.leaked_hashes
    assert not never_created.exists()

    # 2. Subprocess CLI check: public frozen source_id fails fast on training/train_router.py
    leaked_dataset = tmp_path / "leaked_router.jsonl"
    leaked_dataset.write_text(
        json.dumps(
            {
                "source_id": "pub-frozen-router-001",
                "label": "merge",
                "request": _sample_request(
                    "pub-frozen-router-001",
                    request_text="Different text but colliding frozen source_id.",
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    script = Path(__file__).resolve().parent.parent / "training" / "train_router.py"
    cli_out = tmp_path / "never-router-cli.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--dataset",
            str(leaked_dataset),
            "--output",
            str(cli_out),
            "--public-frozen-dir",
            str(public_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 3
    assert "leakage" in proc.stderr.lower()
    assert not cli_out.exists()
