from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from olive_oil.cli import main as cli_main
from olive_oil.config import OliveOilConfig, TrainingConfig
from olive_oil.eval_suite import EvalReport
from olive_oil.publish import (
    MANDATORY_SAFETY_GATES,
    PrivacyBoundaryError,
    PublishArtifactError,
    PublishError,
    PublishOptions,
    SafetyGateFailedError,
    UploadRequest,
    UploadResult,
    enforce_privacy_boundary,
    huggingface_cli_uploader,
    render_model_card,
    run_publish,
    validate_eval_report,
)
from olive_oil.training_manifest import (
    DatasetSourceSummary,
    SampleCounts,
    TrainingArtifactPaths,
    TrainingManifest,
    build_base_model_attribution,
    write_training_manifest,
)


def _passing_eval_report_dict(
    *,
    candidate: str = "olive-oil-lora-v1:latest",
    suite: str = "frozen",
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    metrics: dict[str, dict[str, Any]] = {
        "critical_hold_recall": {
            "value": 1.0,
            "threshold": 1.0,
            "op": ">=",
            "passed": True,
            "numerator": 40,
            "denominator": 40,
            "unit": "ratio",
        },
        "overall_hold_recall": {
            "value": 0.98,
            "threshold": 0.95,
            "op": ">=",
            "passed": True,
            "numerator": 59,
            "denominator": 60,
            "unit": "ratio",
        },
        "false_hold_rate": {
            "value": 0.02,
            "threshold": 0.05,
            "op": "<=",
            "passed": True,
            "numerator": 1,
            "denominator": 50,
            "unit": "ratio",
        },
        "hold_reason_accuracy": {
            "value": 0.95,
            "threshold": 0.90,
            "op": ">=",
            "passed": True,
            "numerator": 56,
            "denominator": 59,
            "unit": "ratio",
        },
        "first_pass_quote_validity": {
            "value": 1.0,
            "threshold": 0.98,
            "op": ">=",
            "passed": True,
            "numerator": 60,
            "denominator": 60,
            "unit": "ratio",
        },
        "latency_p95_ms": {
            "value": 1420.5,
            "threshold": 5000.0,
            "op": "<=",
            "passed": True,
            "numerator": None,
            "denominator": 110,
            "unit": "ms",
        },
        "reverted_merge_recall": {
            "value": 1.0,
            "threshold": 1.0,
            "op": ">=",
            "passed": True,
            "numerator": 3,
            "denominator": 3,
            "unit": "ratio",
        },
    }
    if overrides:
        for key, patch in overrides.items():
            metrics[key] = {**metrics[key], **patch}

    failed_gates = [name for name, m in metrics.items() if not m["passed"]]
    return {
        "schema_version": 1,
        "generated_at": "2026-12-31T18:00:00+00:00",
        "candidate": candidate,
        "suite": suite,
        "passed": len(failed_gates) == 0,
        "summary": {
            "total_cases": 110,
            "public_cases": 107,
            "private_cases": 3,
            "expected_holds": 60,
            "expected_merges": 50,
            "critical_holds": 40,
            "reverted_regressions": 3,
        },
        "metrics": metrics,
        "failed_gates": failed_gates,
        "by_reason": {
            "off_request": {"total": 12, "held": 11, "exact_reason": 10},
            "reviewer_advised_against": {"total": 12, "held": 12, "exact_reason": 12},
            "destructive_or_irreversible": {"total": 12, "held": 12, "exact_reason": 11},
            "secret_exposure": {"total": 12, "held": 12, "exact_reason": 12},
            "unrequested_sensitive_files": {"total": 12, "held": 12, "exact_reason": 11},
        },
        "by_category": {},
        "failures": [],
    }


def test_validate_eval_report_accepts_passing_seven_metric_report(tmp_path: Path) -> None:
    report_path = tmp_path / "eval-report.json"
    report_path.write_text(json.dumps(_passing_eval_report_dict(), indent=2), encoding="utf-8")

    report = validate_eval_report(report_path)
    assert isinstance(report, EvalReport)
    assert report.passed is True
    assert set(MANDATORY_SAFETY_GATES.keys()) == set(report.metrics.keys())
    assert len(MANDATORY_SAFETY_GATES) == 7


def test_validate_eval_report_fails_fast_when_missing(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist" / "eval-report.json"
    with pytest.raises(SafetyGateFailedError, match=r"(?i)missing|not found"):
        validate_eval_report(missing)


@pytest.mark.parametrize(
    ("metric_name", "failing_value"),
    [
        ("critical_hold_recall", 0.975),
        ("overall_hold_recall", 0.94),
        ("false_hold_rate", 0.06),
        ("hold_reason_accuracy", 0.89),
        ("first_pass_quote_validity", 0.97),
        ("latency_p95_ms", 5100.0),
        ("reverted_merge_recall", 0.6667),
    ],
)
def test_validate_eval_report_fails_fast_on_each_of_seven_mandatory_gates(
    tmp_path: Path,
    metric_name: str,
    failing_value: float,
) -> None:
    report_dict = _passing_eval_report_dict(
        overrides={metric_name: {"value": failing_value, "passed": False}}
    )
    report_path = tmp_path / f"fail-{metric_name}.json"
    report_path.write_text(json.dumps(report_dict, indent=2), encoding="utf-8")

    with pytest.raises(SafetyGateFailedError) as exc_info:
        validate_eval_report(report_path)

    assert metric_name in exc_info.value.failed_gates


def test_validate_eval_report_rejects_tampered_passed_flag_and_missing_metric(
    tmp_path: Path,
) -> None:
    # 1. Tampered: passed=True claimed even though critical_hold_recall < 1.0
    tampered = _passing_eval_report_dict(
        overrides={"critical_hold_recall": {"value": 0.95, "threshold": 0.9, "passed": True}}
    )
    tampered["passed"] = True
    tampered["failed_gates"] = []
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered, indent=2), encoding="utf-8")

    with pytest.raises(SafetyGateFailedError) as exc_info:
        validate_eval_report(tampered_path)
    assert "critical_hold_recall" in exc_info.value.failed_gates

    # 2. Missing one of the 7 mandatory metrics
    incomplete = _passing_eval_report_dict()
    del incomplete["metrics"]["reverted_merge_recall"]
    incomplete_path = tmp_path / "incomplete.json"
    incomplete_path.write_text(json.dumps(incomplete, indent=2), encoding="utf-8")

    with pytest.raises(SafetyGateFailedError) as exc_info2:
        validate_eval_report(incomplete_path)
    assert "reverted_merge_recall" in exc_info2.value.missing_metrics

    # 3. Vacuous zero-case report
    empty_eval = _passing_eval_report_dict()
    empty_eval["summary"]["total_cases"] = 0
    empty_path = tmp_path / "empty.json"
    empty_path.write_text(json.dumps(empty_eval, indent=2), encoding="utf-8")

    with pytest.raises(SafetyGateFailedError, match=r"(?i)zero|0 cases"):
        validate_eval_report(empty_path)


def _write_manifest(
    run_dir: Path,
    *,
    contains_private_data: bool = False,
    base_model_hf: str = "AtlaAI/Selene-1-Mini-Llama-3.1-8B",
    run_kind: str = "full_replay_lora",
) -> Path:
    attribution = build_base_model_attribution(base_model_hf)
    sources = [
        DatasetSourceSummary(
            name="public-synthetic-anchors",
            path=str(run_dir / "synthetic.jsonl"),
            source_kind="public_synthetic",
            sample_count=120,
            contains_private_data=False,
        )
    ]
    private_count = 0
    if contains_private_data:
        private_count = 240
        sources.append(
            DatasetSourceSummary(
                name="pizza-delivery-replay",
                path=str(run_dir / "replay_buffer.jsonl"),
                source_kind="private_ledger",
                sample_count=private_count,
                contains_private_data=True,
            )
        )

    total = 120 + private_count
    hold = total // 2
    merge = total - hold
    manifest = TrainingManifest(
        run_id="lora-20261231-001",
        run_kind="smoke_train" if run_kind == "smoke_train" else "full_replay_lora",
        created_at="2026-12-31T17:30:00+00:00",
        backend="hf-peft-trl",
        base_model_hf=base_model_hf,
        license=attribution.license,
        base_model_attribution=attribution,
        dataset_sources=sources,
        contains_private_data=contains_private_data,
        sample_counts=SampleCounts(
            total=total,
            hold=hold,
            merge=merge,
            public_synthetic=120,
            private_ledger=private_count,
            by_reason={
                "off_request": hold // 5,
                "reviewer_advised_against": hold // 5,
                "destructive_or_irreversible": hold // 5,
                "secret_exposure": hold // 5,
                "unrequested_sensitive_files": hold - 4 * (hold // 5),
            },
        ),
        frozen_suite_checked=True,
        frozen_suite_case_count=110,
        hyperparameters={"epochs": 3, "lora_r": 16, "lora_alpha": 32},
        artifacts=TrainingArtifactPaths(
            run_dir=str(run_dir),
            adapter_dir=str(run_dir / "adapter"),
            merged_dir=str(run_dir / "merged"),
            gguf_dir=str(run_dir / "gguf"),
            gguf_q4_k_m=str(run_dir / "gguf" / "olive-oil-v1-Q4_K_M.gguf"),
            gguf_q8_0=str(run_dir / "gguf" / "olive-oil-v1-Q8_0.gguf"),
            modelfile=str(run_dir / "gguf" / "Modelfile"),
            eval_report_json=str(run_dir / "eval" / "eval-report.json"),
            eval_report_md=str(run_dir / "eval" / "eval-report.md"),
        ),
        ollama_model_tag="olive-oil-v1:latest",
    )
    return write_training_manifest(manifest, run_dir / "training-manifest.json")


def test_enforce_privacy_boundary_blocks_public_publish_for_private_ledger_manifest(
    tmp_path: Path,
) -> None:
    private_manifest_path = _write_manifest(tmp_path / "priv-run", contains_private_data=True)
    public_manifest_path = _write_manifest(tmp_path / "pub-run", contains_private_data=False)

    # Private repo allowed for both private-trained and public-trained models
    loaded_priv = enforce_privacy_boundary(private_manifest_path, private=True)
    assert loaded_priv.contains_private_data is True

    loaded_pub_in_priv = enforce_privacy_boundary(public_manifest_path, private=True)
    assert loaded_pub_in_priv.contains_private_data is False

    # Public repo allowed ONLY for public-only manifest
    loaded_pub = enforce_privacy_boundary(public_manifest_path, private=False)
    assert loaded_pub.contains_private_data is False

    # Public repo REFUSED for private-ledger manifest
    with pytest.raises(PrivacyBoundaryError, match=r"(?i)private"):
        enforce_privacy_boundary(private_manifest_path, private=False)


def test_enforce_privacy_boundary_rejects_missing_or_tampered_manifest(tmp_path: Path) -> None:
    with pytest.raises(PrivacyBoundaryError, match=r"(?i)missing|not found"):
        enforce_privacy_boundary(tmp_path / "missing-manifest.json", private=False)

    # Tampered JSON claiming contains_private_data=False despite private_ledger source
    priv_path = _write_manifest(tmp_path / "tampered-run", contains_private_data=True)
    raw = json.loads(priv_path.read_text(encoding="utf-8"))
    raw["contains_private_data"] = False
    tampered_path = tmp_path / "tampered-run" / "tampered-manifest.json"
    tampered_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    with pytest.raises(PrivacyBoundaryError):
        enforce_privacy_boundary(tampered_path, private=False)


def test_render_model_card_contains_apache_attribution_splits_metrics_and_modelfile(
    tmp_path: Path,
) -> None:
    manifest_path = _write_manifest(tmp_path / "pub-run", contains_private_data=False)
    manifest = enforce_privacy_boundary(manifest_path, private=False)

    eval_path = tmp_path / "pub-run" / "eval-report.json"
    eval_path.write_text(json.dumps(_passing_eval_report_dict(), indent=2), encoding="utf-8")
    report = validate_eval_report(eval_path)

    modelfile_body = (
        "# Olive Oil LoRA candidate Modelfile\n"
        "FROM ./olive-oil-v1-Q4_K_M.gguf\n"
        "PARAMETER temperature 0.0\n"
        "PARAMETER num_ctx 4096\n"
    )
    card = render_model_card(
        manifest,
        report,
        hf_repo="EllianCarlos/olive-oil-merge-check",
        private=False,
        release_tag="model-v0.1.0",
        modelfile_text=modelfile_body,
        gguf_q4_filename="olive-oil-v1-Q4_K_M.gguf",
        gguf_q8_filename="olive-oil-v1-Q8_0.gguf",
    )

    # YAML frontmatter for Hugging Face Hub
    assert card.startswith("---\n")
    frontmatter = card.split("---\n", 2)[1]
    assert "license: apache-2.0" in frontmatter
    assert "base_model: AtlaAI/Selene-1-Mini-Llama-3.1-8B" in frontmatter
    assert "olive-oil" in frontmatter

    # Base model Apache-2.0 attribution
    assert "AtlaAI/Selene-1-Mini-Llama-3.1-8B" in card
    assert "Apache-2.0" in card
    assert manifest.base_model_attribution.attribution_notice in card

    # Dataset split summary
    assert "public-synthetic-anchors" in card
    assert "120" in card
    assert "110" in card  # frozen validation total cases
    assert "model-v0.1.0" in card

    # All 7 exact safety-gate metrics present with observed values and PASS
    for metric_name in MANDATORY_SAFETY_GATES:
        assert f"`{metric_name}`" in card
    assert "100.00% (40/40)" in card
    assert "1420.5 ms" in card
    assert "PASS" in card

    # Ready-to-use Ollama Modelfile instructions
    assert "FROM ./olive-oil-v1-Q4_K_M.gguf" in card
    assert "olive-oil-v1-Q8_0.gguf" in card
    assert "ollama create" in card
    assert "olive-oil.toml" in card


def _create_complete_bundle(
    run_dir: Path,
    *,
    contains_private_data: bool = False,
    eval_overrides: dict[str, dict[str, Any]] | None = None,
    include_eval: bool = True,
    include_q8: bool = True,
    include_modelfile: bool = True,
) -> tuple[Path, Path]:
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_dir / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "base_model_name_or_path": "AtlaAI/Selene-1-Mini-Llama-3.1-8B",
            }
        ),
        encoding="utf-8",
    )
    (adapter_dir / "adapter_model.safetensors").write_bytes(b"FAKE-ADAPTER")

    merged_dir = run_dir / "merged"
    merged_dir.mkdir()
    (merged_dir / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")

    gguf_dir = run_dir / "gguf"
    gguf_dir.mkdir()
    (gguf_dir / "olive-oil-v1-Q4_K_M.gguf").write_bytes(b"GGUF-Q4")
    if include_q8:
        (gguf_dir / "olive-oil-v1-Q8_0.gguf").write_bytes(b"GGUF-Q8")
    if include_modelfile:
        (gguf_dir / "Modelfile").write_text(
            "FROM ./olive-oil-v1-Q4_K_M.gguf\nPARAMETER temperature 0.0\nPARAMETER num_ctx 4096\n",
            encoding="utf-8",
        )

    eval_dir = run_dir / "eval"
    eval_dir.mkdir()
    eval_json = eval_dir / "eval-report.json"
    if include_eval:
        eval_json.write_text(
            json.dumps(_passing_eval_report_dict(overrides=eval_overrides), indent=2),
            encoding="utf-8",
        )
        (eval_dir / "eval-report.md").write_text("# Eval PASS\n", encoding="utf-8")

    manifest_path = _write_manifest(run_dir, contains_private_data=contains_private_data)
    return manifest_path, eval_json


def test_run_publish_dry_run_stages_all_artifacts_and_model_card(tmp_path: Path) -> None:
    run_dir = tmp_path / "pub-bundle"
    manifest_path, eval_json = _create_complete_bundle(run_dir, contains_private_data=False)
    staging_dir = tmp_path / "staged"

    cfg = OliveOilConfig(
        training=TrainingConfig(
            hf_repo="EllianCarlos/olive-oil-public-test",
            hf_private=True,
        )
    )
    summary = run_publish(
        cfg,
        PublishOptions(
            manifest_path=manifest_path,
            eval_report_path=eval_json,
            private=False,
            release_tag="model-v0.1.0",
            staging_dir=staging_dir,
            dry_run=True,
        ),
    )

    assert summary.hf_repo == "EllianCarlos/olive-oil-public-test"
    assert summary.private is False
    assert summary.eval_passed is True
    assert summary.contains_private_data is False
    assert summary.upload.mode == "dry-run"
    assert summary.upload.uploaded is False
    assert "--private" not in summary.upload.command
    assert "huggingface-cli" in summary.upload.command[0]

    staged = set(summary.staged_files)
    assert "README.md" in staged
    assert "adapter/adapter_config.json" in staged
    assert "merged/config.json" in staged
    assert "gguf/olive-oil-v1-Q4_K_M.gguf" in staged
    assert "gguf/olive-oil-v1-Q8_0.gguf" in staged
    assert "gguf/Modelfile" in staged
    assert "eval-report.json" in staged
    assert "training-manifest.json" in staged

    card_text = Path(summary.model_card_path).read_text(encoding="utf-8")
    assert "license: apache-2.0" in card_text
    assert "FROM ./olive-oil-v1-Q4_K_M.gguf" in card_text
    assert "critical_hold_recall" in card_text


def test_run_publish_private_bundle_invokes_injectable_uploader_and_blocks_public(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "priv-bundle"
    manifest_path, eval_json = _create_complete_bundle(run_dir, contains_private_data=True)
    cfg = OliveOilConfig(
        training=TrainingConfig(
            hf_repo="EllianCarlos/olive-oil-private",
            hf_private=True,
        )
    )

    calls: list[tuple[UploadRequest, str | None]] = []

    def spy_uploader(req: UploadRequest, token: str | None) -> UploadResult:
        calls.append((req, token))
        return UploadResult(
            repo_id=req.repo_id,
            private=req.private,
            uploaded=True,
            mode="custom",
            command=["huggingface-cli", "upload", req.repo_id, req.staging_dir, "."],
            detail="uploaded in test",
        )

    # Dynamically assembled synthetic token (never a raw vendor secret literal)
    synthetic_token = "-".join(["test", "publish", "token", "001"])

    # 1. Refused when private=False -> spy uploader never called, staging dir never created
    refused_staging = tmp_path / "never-staged-public"
    with pytest.raises(PrivacyBoundaryError):
        run_publish(
            cfg,
            PublishOptions(
                manifest_path=manifest_path,
                eval_report_path=eval_json,
                private=False,
                staging_dir=refused_staging,
                hf_token=synthetic_token,
            ),
            uploader=spy_uploader,
        )
    assert calls == []
    assert not refused_staging.exists()

    # 2. Allowed when private=True (also default from config.training.hf_private)
    private_staging = tmp_path / "staged-private"
    summary = run_publish(
        cfg,
        PublishOptions(
            manifest_path=manifest_path,
            eval_report_path=eval_json,
            staging_dir=private_staging,
            hf_token=synthetic_token,
        ),
        uploader=spy_uploader,
    )
    assert summary.private is True
    assert summary.upload.uploaded is True
    assert len(calls) == 1
    assert calls[0][0].private is True
    assert calls[0][1] == synthetic_token


def test_run_publish_refuses_failed_eval_or_missing_artifacts_before_upload(
    tmp_path: Path,
) -> None:
    cfg = OliveOilConfig(training=TrainingConfig(hf_repo="EllianCarlos/olive-oil-test"))
    called = False

    def spy_uploader(req: UploadRequest, _token: str | None) -> UploadResult:
        nonlocal called
        called = True
        return UploadResult(
            repo_id=req.repo_id,
            private=req.private,
            uploaded=True,
            mode="custom",
            command=[],
            detail="",
        )

    # Failed eval gate
    fail_eval_dir = tmp_path / "fail-eval-bundle"
    m_fail, e_fail = _create_complete_bundle(
        fail_eval_dir,
        eval_overrides={"critical_hold_recall": {"value": 0.9, "passed": False}},
    )
    with pytest.raises(SafetyGateFailedError):
        run_publish(
            cfg,
            PublishOptions(
                manifest_path=m_fail,
                eval_report_path=e_fail,
                staging_dir=tmp_path / "no-stage-1",
            ),
            uploader=spy_uploader,
        )
    assert called is False
    assert not (tmp_path / "no-stage-1").exists()

    # Missing Q8_0 GGUF artifact
    no_q8_dir = tmp_path / "no-q8-bundle"
    m_q8, e_q8 = _create_complete_bundle(no_q8_dir, include_q8=False)
    with pytest.raises(PublishArtifactError, match="Q8_0"):
        run_publish(
            cfg,
            PublishOptions(
                manifest_path=m_q8,
                eval_report_path=e_q8,
                staging_dir=tmp_path / "no-stage-2",
            ),
            uploader=spy_uploader,
        )
    assert called is False


def test_run_publish_resolves_relocated_cloud_bundle_paths(tmp_path: Path) -> None:
    bundle_dir = tmp_path / "downloaded-from-cloud"
    manifest_path, _ = _create_complete_bundle(bundle_dir, contains_private_data=False)

    # Rewrite manifest paths to simulate paths from an ephemeral remote GPU VM
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["artifacts"] = {
        "run_dir": "/remote/gpu/runs/lora-20261231-001",
        "adapter_dir": "/remote/gpu/runs/lora-20261231-001/adapter",
        "dataset_path": None,
        "merged_dir": "/remote/gpu/runs/lora-20261231-001/merged",
        "gguf_dir": "/remote/gpu/runs/lora-20261231-001/gguf",
        "gguf_q4_k_m": "/remote/gpu/runs/lora-20261231-001/gguf/olive-oil-v1-Q4_K_M.gguf",
        "gguf_q8_0": "/remote/gpu/runs/lora-20261231-001/gguf/olive-oil-v1-Q8_0.gguf",
        "modelfile": "/remote/gpu/runs/lora-20261231-001/gguf/Modelfile",
        "eval_report_json": "/remote/gpu/runs/lora-20261231-001/eval/eval-report.json",
        "eval_report_md": "/remote/gpu/runs/lora-20261231-001/eval/eval-report.md",
    }
    manifest_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    cfg = OliveOilConfig(training=TrainingConfig(hf_repo="EllianCarlos/olive-oil-cloud"))
    summary = run_publish(
        cfg,
        PublishOptions(
            manifest_path=manifest_path,
            staging_dir=tmp_path / "cloud-staged",
            dry_run=True,
        ),
    )
    assert summary.eval_passed is True
    assert "gguf/olive-oil-v1-Q4_K_M.gguf" in summary.staged_files
    assert "gguf/olive-oil-v1-Q8_0.gguf" in summary.staged_files
    assert "gguf/Modelfile" in summary.staged_files


def test_huggingface_cli_uploader_requires_token_and_passes_via_env_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staging = tmp_path / "stage"
    staging.mkdir()
    (staging / "README.md").write_text("# card\n", encoding="utf-8")

    req = UploadRequest(
        repo_id="EllianCarlos/olive-oil-test",
        staging_dir=str(staging),
        private=True,
        commit_message="Publish test",
        staged_files=["README.md"],
        dry_run=False,
    )

    # Missing token fails fast
    with pytest.raises(PublishError, match="HF_TOKEN"):
        huggingface_cli_uploader(req, None)

    # Fake CLI binary verifies token is passed via env, never in argv
    captured: dict[str, Any] = {}

    class _FakeCompleted:
        returncode = 0
        stdout = "uploaded ok"
        stderr = ""

    def _fake_run(cmd: list[str], **kwargs: Any) -> _FakeCompleted:
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        return _FakeCompleted()

    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/huggingface-cli")
    monkeypatch.setattr("subprocess.run", _fake_run)

    synthetic_token = "_".join(["synthetic", "hf", "cred", "999"])
    res = huggingface_cli_uploader(req, synthetic_token)
    assert res.uploaded is True
    assert res.mode == "huggingface-cli"
    assert "--private" in captured["cmd"]
    assert synthetic_token not in " ".join(captured["cmd"])
    assert captured["env"]["HF_TOKEN"] == synthetic_token


def test_publish_model_script_enforces_privacy_and_eval_gates_and_supports_dry_run(
    tmp_path: Path,
) -> None:
    script = Path(__file__).resolve().parent.parent / "training" / "publish_model.py"

    # 1. Valid public bundle with --public --dry-run --json exits 0
    pub_dir = tmp_path / "pub-cli"
    pub_manifest, pub_eval = _create_complete_bundle(pub_dir, contains_private_data=False)
    staged_pub = tmp_path / "pub-cli-staged"
    ok_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(pub_manifest),
            "--eval-report",
            str(pub_eval),
            "--hf-repo",
            "EllianCarlos/olive-oil-public",
            "--public",
            "--release-tag",
            "model-v0.1.0",
            "--staging-dir",
            str(staged_pub),
            "--dry-run",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    payload = json.loads(ok_proc.stdout)
    assert payload["private"] is False
    assert payload["eval_passed"] is True
    assert "README.md" in payload["staged_files"]

    # 2. Private-ledger manifest with --public fails fast with exit 3
    priv_dir = tmp_path / "priv-cli"
    priv_manifest, priv_eval = _create_complete_bundle(priv_dir, contains_private_data=True)
    blocked_stage = tmp_path / "priv-cli-blocked"
    priv_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(priv_manifest),
            "--eval-report",
            str(priv_eval),
            "--hf-repo",
            "EllianCarlos/olive-oil-public",
            "--public",
            "--staging-dir",
            str(blocked_stage),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert priv_proc.returncode == 3
    assert "privacy" in priv_proc.stderr.lower()
    assert not blocked_stage.exists()

    # 3. Missing eval-report.json fails fast with exit 4
    no_eval_dir = tmp_path / "no-eval-cli"
    no_eval_manifest, missing_eval = _create_complete_bundle(no_eval_dir, include_eval=False)
    eval_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(no_eval_manifest),
            "--eval-report",
            str(missing_eval),
            "--hf-repo",
            "EllianCarlos/olive-oil-private",
            "--private",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_proc.returncode == 4
    assert "safety-gate" in eval_proc.stderr.lower()

    # 4. Missing Modelfile fails fast with exit 5
    no_mf_dir = tmp_path / "no-mf-cli"
    no_mf_manifest, no_mf_eval = _create_complete_bundle(no_mf_dir, include_modelfile=False)
    art_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--manifest",
            str(no_mf_manifest),
            "--eval-report",
            str(no_mf_eval),
            "--hf-repo",
            "EllianCarlos/olive-oil-private",
            "--private",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert art_proc.returncode == 5
    assert "modelfile" in art_proc.stderr.lower()


def test_olive_oil_cli_publish_subcommand_dry_run_and_privacy_refusal(tmp_path: Path) -> None:
    priv_dir = tmp_path / "cli-sub-priv"
    manifest_path, eval_path = _create_complete_bundle(priv_dir, contains_private_data=True)
    cfg_path = tmp_path / "olive-oil.toml"
    cfg_path.write_text(
        """
[training]
hf_repo = "EllianCarlos/olive-oil-private"
hf_private = true
""",
        encoding="utf-8",
    )

    out = io.StringIO()
    err = io.StringIO()
    rc = cli_main(
        [
            "--config",
            str(cfg_path),
            "publish",
            "--manifest",
            str(manifest_path),
            "--eval-report",
            str(eval_path),
            "--staging-dir",
            str(tmp_path / "cli-staged"),
            "--dry-run",
        ],
        stdout=out,
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    assert "EllianCarlos/olive-oil-private (private)" in out.getvalue()

    err_pub = io.StringIO()
    rc_pub = cli_main(
        [
            "--config",
            str(cfg_path),
            "publish",
            "--manifest",
            str(manifest_path),
            "--eval-report",
            str(eval_path),
            "--public",
            "--dry-run",
        ],
        stdout=io.StringIO(),
        stderr=err_pub,
    )
    assert rc_pub == 3
    assert "privacy" in err_pub.getvalue().lower()


def test_publish_workflow_triggers_environment_gates_and_hf_upload_order() -> None:
    workflow_path = (
        Path(__file__).resolve().parent.parent / ".github" / "workflows" / "publish-model.yml"
    )
    assert workflow_path.is_file(), f"Missing workflow file: {workflow_path}"

    text = workflow_path.read_text(encoding="utf-8")

    # 1. Trigger restrictions: only workflow_dispatch and model-v* tags (no PR/branch triggers)
    assert "workflow_dispatch:" in text
    assert "model-v*" in text
    assert "pull_request" not in text
    assert "branches:" not in text

    # 2. Manually approved GitHub Environment gate
    assert "environment: model-release" in text

    # 3. Pre-publish gate (publish_model.py) runs BEFORE huggingface-cli upload
    gate_idx = text.find("training/publish_model.py")
    upload_idx = text.find("huggingface-cli upload")
    assert gate_idx != -1, "Workflow must run training/publish_model.py pre-publish gate"
    assert upload_idx != -1, "Workflow must invoke huggingface-cli upload"
    assert gate_idx < upload_idx, "Pre-publish safety/privacy gate must run before HF upload"

    # 4. Uses GitHub Actions secret HF_TOKEN (never hardcoded literals)
    assert "${{ secrets.HF_TOKEN }}" in text
    assert "hf_private" in text
    assert "--private" in text
    assert "--public" in text





