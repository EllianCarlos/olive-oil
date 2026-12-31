from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from olive_oil.cloud_runner import (
    AWSCloudProvider,
    AzureCloudProvider,
    CloudCommandError,
    CloudConfigError,
    CloudJobSpec,
    CloudRunOptions,
    CloudTerminationError,
    CloudTimeoutError,
    CommandResult,
    GCPCloudProvider,
    VMInstance,
    build_aws_boot_command,
    build_aws_s3_upload_command,
    build_aws_terminate_command,
    build_azure_boot_command,
    build_azure_storage_upload_command,
    build_azure_terminate_command,
    build_gcp_boot_command,
    build_gcp_storage_upload_command,
    build_gcp_terminate_command,
    run_cloud_lora_job,
)
from olive_oil.config import OliveOilConfig, TrainingConfig, load_config
from olive_oil.replay import ReplayBufferEntry
from olive_oil.training_manifest import load_training_manifest


def _make_spec(
    tmp_path: Path,
    *,
    provider: str,
    instance_type: str,
    spot: bool,
    artifact_bucket: str,
    region: str = "",
    zone: str = "",
    project: str = "",
    resource_group: str = "",
    image: str = "",
) -> CloudJobSpec:
    return CloudJobSpec(
        run_id="lora-20261231T000000Z-abc123",
        provider=provider,  # type: ignore[arg-type]
        instance_type=instance_type,
        spot=spot,
        artifact_bucket=artifact_bucket,
        base_model_hf="AtlaAI/Selene-1-Mini-Llama-3.1-8B",
        dataset_path=tmp_path / "full_replay.jsonl",
        run_dir=tmp_path / "run",
        timeout_secs=1800,
        region=region,
        zone=zone,
        project=project,
        resource_group=resource_group,
        image=image,
    )


def test_training_config_supports_optional_cloud_fields_and_env_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "olive-oil.toml"
    cfg_file.write_text(
        """
[training]
provider = "gcp"
instance_type = "g2-standard-4"
spot = false
artifact_bucket = "gs://custom-bucket-42"
base_model_hf = "flowaicom/Flow-Judge-v0.1"
region = "us-central1"
zone = "us-central1-a"
project = "custom-proj"
job_timeout_secs = 3600
termination_retries = 4
rare_class_anchors_per_reason = 5
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file, env={})
    assert cfg.training.provider == "gcp"
    assert cfg.training.instance_type == "g2-standard-4"
    assert cfg.training.spot is False
    assert cfg.training.artifact_bucket == "gs://custom-bucket-42"
    assert cfg.training.region == "us-central1"
    assert cfg.training.zone == "us-central1-a"
    assert cfg.training.project == "custom-proj"
    assert cfg.training.job_timeout_secs == 3600
    assert cfg.training.termination_retries == 4
    assert cfg.training.rare_class_anchors_per_reason == 5

    # Env aliases override TOML values cleanly
    cfg_env = load_config(
        cfg_file,
        env={
            "OLIVE_OIL_TRAINING_PROVIDER": "azure",
            "OLIVE_OIL_TRAINING_INSTANCE_TYPE": "Standard_NC4as_T4_v3",
            "OLIVE_OIL_TRAINING_SPOT": "true",
            "OLIVE_OIL_TRAINING_ARTIFACT_BUCKET": "az://custom-container",
            "OLIVE_OIL_TRAINING_BASE_MODEL_HF": "Qwen/Qwen3-4B",
        },
    )
    assert cfg_env.training.provider == "azure"
    assert cfg_env.training.instance_type == "Standard_NC4as_T4_v3"
    assert cfg_env.training.spot is True
    assert cfg_env.training.artifact_bucket == "az://custom-container"
    assert cfg_env.training.base_model_hf == "Qwen/Qwen3-4B"


def test_aws_command_builders_use_configured_settings_without_hardcoded_defaults(
    tmp_path: Path,
) -> None:
    spot_spec = _make_spec(
        tmp_path,
        provider="aws",
        instance_type="g6.xlarge",
        spot=True,
        artifact_bucket="s3://user-configured-bucket",
        region="eu-west-1",
        image="ami-custom12345",
    )
    boot_cmd = build_aws_boot_command(spot_spec)
    assert boot_cmd[:3] == ["aws", "ec2", "run-instances"]
    assert "--instance-type" in boot_cmd
    assert boot_cmd[boot_cmd.index("--instance-type") + 1] == "g6.xlarge"
    assert "--instance-market-options" in boot_cmd
    assert "--region" in boot_cmd
    assert boot_cmd[boot_cmd.index("--region") + 1] == "eu-west-1"
    assert "--image-id" in boot_cmd
    assert boot_cmd[boot_cmd.index("--image-id") + 1] == "ami-custom12345"

    # On-demand omits spot market options and omits region when user leaves it unset
    od_spec = _make_spec(
        tmp_path,
        provider="aws",
        instance_type="g5.xlarge",
        spot=False,
        artifact_bucket="s3://another-bucket",
    )
    od_boot = build_aws_boot_command(od_spec)
    assert "--instance-market-options" not in od_boot
    assert "--region" not in od_boot
    assert od_boot[od_boot.index("--instance-type") + 1] == "g5.xlarge"

    upload_cmd = build_aws_s3_upload_command(
        tmp_path / "bundle",
        "s3://user-configured-bucket/runs/lora-1",
        region="eu-west-1",
        recursive=True,
    )
    assert upload_cmd[:3] == ["aws", "s3", "cp"]
    assert "--recursive" in upload_cmd
    assert "s3://user-configured-bucket/runs/lora-1" in upload_cmd

    vm = VMInstance(
        instance_id="i-0abc123def456",
        provider="aws",
        instance_type="g6.xlarge",
        spot=True,
        region="eu-west-1",
    )
    term_cmd = build_aws_terminate_command(vm, spot_spec)
    assert term_cmd[:3] == ["aws", "ec2", "terminate-instances"]
    assert "--instance-ids" in term_cmd
    assert "i-0abc123def456" in term_cmd
    assert "--region" in term_cmd


def test_gcp_and_azure_command_builders_reflect_spot_and_instance_types(tmp_path: Path) -> None:
    gcp_spec = _make_spec(
        tmp_path,
        provider="gcp",
        instance_type="g2-standard-4",
        spot=True,
        artifact_bucket="gs://team-olive-artifacts",
        zone="us-west1-b",
        project="team-project-1",
    )
    gcp_boot = build_gcp_boot_command(gcp_spec)
    assert gcp_boot[:4] == ["gcloud", "compute", "instances", "create"]
    assert "--machine-type=g2-standard-4" in gcp_boot
    assert "--provisioning-model=SPOT" in gcp_boot
    assert "--zone=us-west1-b" in gcp_boot
    assert "--project=team-project-1" in gcp_boot

    gcp_up = build_gcp_storage_upload_command(
        tmp_path / "bundle",
        "gs://team-olive-artifacts/runs/r1",
        recursive=True,
    )
    assert gcp_up[:3] == ["gcloud", "storage", "cp"]
    assert "--recursive" in gcp_up

    gcp_vm = VMInstance(
        instance_id="olive-oil-r1",
        provider="gcp",
        instance_type="g2-standard-4",
        spot=True,
        zone="us-west1-b",
    )
    gcp_term = build_gcp_terminate_command(gcp_vm, gcp_spec)
    assert gcp_term[:4] == ["gcloud", "compute", "instances", "delete"]
    assert "olive-oil-r1" in gcp_term
    assert "--quiet" in gcp_term

    az_spec = _make_spec(
        tmp_path,
        provider="azure",
        instance_type="Standard_NV36ads_A10_v5",
        spot=True,
        artifact_bucket="az://olive-storage/olive-container",
        resource_group="rg-olive-gpu",
        region="eastus",
    )
    az_boot = build_azure_boot_command(az_spec)
    assert az_boot[:3] == ["az", "vm", "create"]
    assert "--size" in az_boot
    assert az_boot[az_boot.index("--size") + 1] == "Standard_NV36ads_A10_v5"
    assert "--priority" in az_boot
    assert az_boot[az_boot.index("--priority") + 1] == "Spot"
    assert "--resource-group" in az_boot
    assert az_boot[az_boot.index("--resource-group") + 1] == "rg-olive-gpu"

    az_up = build_azure_storage_upload_command(
        tmp_path / "bundle",
        "az://olive-storage/olive-container/runs/r1",
    )
    assert az_up[:4] == ["az", "storage", "blob", "upload-batch"]

    az_vm = VMInstance(
        instance_id="olive-oil-az-1",
        provider="azure",
        instance_type="Standard_NV36ads_A10_v5",
        spot=True,
    )
    az_term = build_azure_terminate_command(az_vm, az_spec)
    assert az_term[:3] == ["az", "vm", "delete"]
    assert "--yes" in az_term


def test_remote_providers_reject_missing_bucket_or_instance_type_before_boot(
    tmp_path: Path,
) -> None:
    cfg = OliveOilConfig(training=TrainingConfig(provider="aws", artifact_bucket=""))
    aws = AWSCloudProvider(cfg)
    bad_spec = _make_spec(
        tmp_path,
        provider="aws",
        instance_type="g6.xlarge",
        spot=True,
        artifact_bucket="",
    )
    with pytest.raises(CloudConfigError, match="artifact_bucket"):
        aws.validate_config(bad_spec)

    gcp = GCPCloudProvider(cfg)
    bad_gcp = _make_spec(
        tmp_path,
        provider="gcp",
        instance_type="",
        spot=True,
        artifact_bucket="gs://valid-bucket",
    )
    with pytest.raises(CloudConfigError, match="instance_type"):
        gcp.validate_config(bad_gcp)

    azure = AzureCloudProvider(cfg)
    bad_az = _make_spec(
        tmp_path,
        provider="azure",
        instance_type="Standard_NC4as_T4_v3",
        spot=True,
        artifact_bucket="s3://wrong-scheme",
    )
    with pytest.raises(CloudConfigError, match="artifact_bucket"):
        azure.validate_config(bad_az)


# ---------------------------------------------------------------------------
# Slice 2: Ephemeral lifecycle & unconditional VM termination guarantees
# ---------------------------------------------------------------------------


def _sample_replay_entry(
    source_id: str,
    *,
    is_hold: bool = False,
    patch: str = "diff --git a/src/app.py b/src/app.py\n+++ b/src/app.py\n+TIMEOUT = 10\n",
) -> ReplayBufferEntry:
    from olive_oil.adapters.base import OutcomeKind
    from olive_oil.replay import ReplayBufferEntry
    from olive_oil.schema import (
        CheckRequest,
        Decision,
        DiffFile,
        DiffPayload,
        HoldReason,
        Quote,
        QuoteSource,
        ReviewPayload,
    )

    req = CheckRequest(
        source_id=source_id,
        caller="pizza-delivery",
        repo="owner/service",
        request=f"Update retry configuration for {source_id}.",
        diff=DiffPayload(
            files=[DiffFile(path="src/app.py", status="modified", additions=1, deletions=0)],
            sensitive_files=[],
            patch_summary=patch,
        ),
        review=ReviewPayload(verdict="approve", findings=[], notes=""),
    )
    return ReplayBufferEntry(
        source_id=source_id,
        caller="pizza-delivery",
        repo="owner/service",
        content_hash=f"hash-{source_id}",
        outcome=OutcomeKind.HELD_FIXED if is_hold else OutcomeKind.MERGED_GOOD,
        label=Decision.HOLD if is_hold else Decision.MERGE,
        weight=1.0,
        tags=["gate-held"] if is_hold else ["confirmed-merge"],
        expected_reason=HoldReason.OFF_REQUEST if is_hold else None,
        expected_quote=(
            Quote(source=QuoteSource.DIFF, text="+TIMEOUT = 10") if is_hold else None
        ),
        ingested_at="2026-12-31T00:00:00Z",
        request=req,
    )


def _write_fake_exported_bundle(run_dir: Path, run_id: str, base_model_hf: str) -> None:
    from olive_oil.training_manifest import (
        SampleCounts,
        TrainingArtifactPaths,
        TrainingManifest,
        build_base_model_attribution,
        write_training_manifest,
    )

    adapter_dir = run_dir / "adapter"
    gguf_dir = run_dir / "gguf"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    gguf_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": base_model_hf}) + "\n",
        encoding="utf-8",
    )
    q4 = gguf_dir / f"olive-oil-{run_id}-Q4_K_M.gguf"
    q8 = gguf_dir / f"olive-oil-{run_id}-Q8_0.gguf"
    q4.write_text("GGUF-FAKE-Q4\n", encoding="utf-8")
    q8.write_text("GGUF-FAKE-Q8\n", encoding="utf-8")
    modelfile = gguf_dir / "Modelfile"
    modelfile.write_text(f"FROM ./{q4.name}\nPARAMETER temperature 0.0\n", encoding="utf-8")
    manifest = TrainingManifest(
        run_id=run_id,
        run_kind="full_replay_lora",
        created_at="2026-12-31T00:00:00Z",
        backend="hf-peft-trl",
        base_model_hf=base_model_hf,
        base_model_attribution=build_base_model_attribution(base_model_hf),
        contains_private_data=True,
        sample_counts=SampleCounts(total=22, hold=21, merge=1, private_ledger=2),
        frozen_suite_case_count=10,
        artifacts=TrainingArtifactPaths(
            run_dir=str(run_dir),
            adapter_dir=str(adapter_dir),
            gguf_dir=str(gguf_dir),
            gguf_q4_k_m=str(q4),
            gguf_q8_0=str(q8),
            modelfile=str(modelfile),
        ),
    )
    write_training_manifest(manifest, run_dir / "training-manifest.json")


class _StubCloudProvider:
    """Injectable CloudProvider recording every lifecycle call and simulating failures."""

    provider_name = "aws"

    def __init__(
        self,
        *,
        fail_on: str | None = None,
        fail_exc: BaseException | None = None,
        terminate_fail_count: int = 0,
    ) -> None:
        self.calls: list[str] = []
        self.terminated_ids: list[str] = []
        self.fail_on = fail_on
        self.fail_exc = fail_exc
        self._remaining_term_failures = terminate_fail_count

    def validate_config(self, spec: CloudJobSpec) -> None:
        self.calls.append("validate_config")

    def boot_vm(self, spec: CloudJobSpec) -> VMInstance:
        self.calls.append("boot_vm")
        return VMInstance(
            instance_id=f"i-stub-{spec.run_id}",
            provider="aws",
            instance_type=spec.instance_type,
            spot=spec.spot,
            host="198.51.100.10",
        )

    def upload_inputs(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        self.calls.append("upload_inputs")
        if self.fail_on == "upload_inputs":
            raise self.fail_exc or CloudCommandError("simulated dataset upload failure")
        return f"/tmp/olive-oil/{spec.run_id}/{spec.dataset_path.name}"

    def run_training(self, vm: VMInstance, spec: CloudJobSpec, remote_dataset: str) -> None:
        self.calls.append("run_training")
        if self.fail_on == "run_training":
            raise self.fail_exc or RuntimeError("simulated CUDA OOM during LoRA training")

    def run_export(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        self.calls.append("run_export")
        if self.fail_on == "run_export":
            raise self.fail_exc or CloudTimeoutError("simulated GGUF export timeout")

    def upload_artifacts(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        self.calls.append("upload_artifacts")
        if self.fail_on == "upload_artifacts":
            raise self.fail_exc or CloudCommandError("simulated S3 artifact upload failure")
        _write_fake_exported_bundle(spec.run_dir, spec.run_id, spec.base_model_hf)
        return f"{spec.artifact_bucket}/runs/{spec.run_id}"

    def terminate_vm(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        self.calls.append("terminate_vm")
        if self._remaining_term_failures > 0:
            self._remaining_term_failures -= 1
            raise CloudCommandError("transient terminate API error")
        self.terminated_ids.append(vm.instance_id)


def test_cloud_runner_happy_path_boots_runs_uploads_and_terminates_vm(tmp_path: Path) -> None:
    cfg = OliveOilConfig(
        storage={"data_dir": str(tmp_path / "data")},  # type: ignore[arg-type]
        training=TrainingConfig(
            provider="aws",
            instance_type="g6.xlarge",
            spot=True,
            artifact_bucket="s3://team-artifacts",
            base_model_hf="AtlaAI/Selene-1-Mini-Llama-3.1-8B",
        ),
    )
    stub = _StubCloudProvider()
    entries = [_sample_replay_entry("rb-1", is_hold=True), _sample_replay_entry("rb-2")]

    result = run_cloud_lora_job(
        cfg,
        CloudRunOptions(
            output_dir=tmp_path / "run-ok",
            run_id="lora-happy-01",
            anchors_per_reason=2,
            public_frozen_dir=tmp_path / "empty-frozen",
        ),
        replay_entries=entries,
        provider=stub,  # type: ignore[arg-type]
    )

    assert stub.calls == [
        "validate_config",
        "boot_vm",
        "upload_inputs",
        "run_training",
        "run_export",
        "upload_artifacts",
        "terminate_vm",
    ]
    assert stub.terminated_ids == ["i-stub-lora-happy-01"]
    assert result.vm_terminated is True
    assert result.termination_attempts == 1
    assert result.replay_examples_count == 2
    assert result.synthetic_anchor_count == 10  # 2 per each of the 5 HoldReason classes
    assert Path(result.audit_log_path).is_file()
    audit = json.loads(Path(result.audit_log_path).read_text(encoding="utf-8"))
    assert audit["outcome"] == "succeeded"
    assert audit["vm_terminated"] is True
    assert audit["instance_id"] == "i-stub-lora-happy-01"


@pytest.mark.parametrize(
    ("fail_stage", "exc_cls", "exc_instance"),
    [
        ("upload_inputs", CloudCommandError, CloudCommandError("dataset upload failed")),
        ("run_training", RuntimeError, RuntimeError("training crashed")),
        ("run_training", CloudTimeoutError, CloudTimeoutError("training timed out")),
        ("run_export", CloudTimeoutError, CloudTimeoutError("export timed out")),
        ("upload_artifacts", CloudCommandError, CloudCommandError("artifact upload failed")),
    ],
)
def test_cloud_runner_unconditionally_terminates_vm_on_any_failure_or_timeout(
    tmp_path: Path,
    fail_stage: str,
    exc_cls: type[BaseException],
    exc_instance: BaseException,
) -> None:
    cfg = OliveOilConfig(
        storage={"data_dir": str(tmp_path / "data")},  # type: ignore[arg-type]
        training=TrainingConfig(
            provider="aws",
            instance_type="g6.xlarge",
            spot=True,
            artifact_bucket="s3://team-artifacts",
        ),
    )
    stub = _StubCloudProvider(fail_on=fail_stage, fail_exc=exc_instance)
    run_dir = tmp_path / f"run-fail-{fail_stage}"

    with pytest.raises(exc_cls):
        run_cloud_lora_job(
            cfg,
            CloudRunOptions(
                output_dir=run_dir,
                run_id=f"lora-fail-{fail_stage}",
                anchors_per_reason=1,
                public_frozen_dir=tmp_path / "empty-frozen",
            ),
            replay_entries=[_sample_replay_entry("rb-ok-1")],
            provider=stub,  # type: ignore[arg-type]
        )

    assert stub.terminated_ids == [f"i-stub-lora-fail-{fail_stage}"]
    assert stub.calls[-1] == "terminate_vm"
    audit_file = run_dir / "cloud-run-audit.json"
    assert audit_file.is_file()
    audit = json.loads(audit_file.read_text(encoding="utf-8"))
    assert audit["outcome"] == "failed"
    assert audit["vm_terminated"] is True
    assert audit["termination_attempts"] == 1


def test_cloud_runner_retries_transient_termination_failure_and_raises_if_all_retries_fail(
    tmp_path: Path,
) -> None:
    cfg = OliveOilConfig(
        storage={"data_dir": str(tmp_path / "data")},  # type: ignore[arg-type]
        training=TrainingConfig(
            provider="aws",
            instance_type="g6.xlarge",
            artifact_bucket="s3://team-artifacts",
            termination_retries=3,
        ),
    )
    # 1. Transient failure (fails twice, succeeds on 3rd try)
    retry_stub = _StubCloudProvider(terminate_fail_count=2)
    res = run_cloud_lora_job(
        cfg,
        CloudRunOptions(
            output_dir=tmp_path / "run-retry",
            run_id="lora-retry-ok",
            anchors_per_reason=1,
            public_frozen_dir=tmp_path / "empty-frozen",
        ),
        replay_entries=[_sample_replay_entry("rb-1")],
        provider=retry_stub,  # type: ignore[arg-type]
    )
    assert res.vm_terminated is True
    assert res.termination_attempts == 3
    assert retry_stub.terminated_ids == ["i-stub-lora-retry-ok"]

    # 2. Persistent failure (exhausts all retries -> raises CloudTerminationError)
    stuck_stub = _StubCloudProvider(terminate_fail_count=5)
    stuck_dir = tmp_path / "run-stuck"
    with pytest.raises(CloudTerminationError, match="Failed to terminate ephemeral VM"):
        run_cloud_lora_job(
            cfg,
            CloudRunOptions(
                output_dir=stuck_dir,
                run_id="lora-stuck",
                anchors_per_reason=1,
                termination_retries=2,
                public_frozen_dir=tmp_path / "empty-frozen",
            ),
            replay_entries=[_sample_replay_entry("rb-1")],
            provider=stuck_stub,  # type: ignore[arg-type]
        )
    audit = json.loads((stuck_dir / "cloud-run-audit.json").read_text(encoding="utf-8"))
    assert audit["vm_terminated"] is False
    assert audit["termination_attempts"] == 2


def test_aws_provider_terminates_vm_if_wait_instance_running_times_out(tmp_path: Path) -> None:
    recorded_cmds: list[list[str]] = []

    def fake_executor(argv: Sequence[str], timeout_secs: float | None) -> CommandResult:
        cmd = list(argv)
        recorded_cmds.append(cmd)
        if cmd[:3] == ["aws", "ec2", "run-instances"]:
            return CommandResult(
                argv=cmd,
                returncode=0,
                stdout=json.dumps({"Instances": [{"InstanceId": "i-0bootleak999"}]}),
            )
        if cmd[:3] == ["aws", "ec2", "wait"]:
            return CommandResult(
                argv=cmd,
                returncode=124,
                stderr="wait timed out",
                timed_out=True,
            )
        if cmd[:3] == ["aws", "ec2", "terminate-instances"]:
            return CommandResult(argv=cmd, returncode=0, stdout="{}")
        raise AssertionError(f"Unexpected command: {cmd}")

    cfg = OliveOilConfig(
        storage={"data_dir": str(tmp_path / "data")},  # type: ignore[arg-type]
        training=TrainingConfig(
            provider="aws",
            instance_type="g6.xlarge",
            spot=True,
            artifact_bucket="s3://team-artifacts",
        ),
    )

    with pytest.raises(CloudTimeoutError):
        run_cloud_lora_job(
            cfg,
            CloudRunOptions(
                output_dir=tmp_path / "run-boot-timeout",
                run_id="lora-boot-to",
                anchors_per_reason=1,
                public_frozen_dir=tmp_path / "empty-frozen",
            ),
            replay_entries=[_sample_replay_entry("rb-1")],
            executor=fake_executor,
        )

    terminate_cmds = [c for c in recorded_cmds if c[:3] == ["aws", "ec2", "terminate-instances"]]
    assert len(terminate_cmds) == 1
    assert "i-0bootleak999" in terminate_cmds[0]


@pytest.mark.parametrize(
    ("provider_name", "instance_type", "bucket", "boot_prefix", "term_prefix"),
    [
        (
            "aws",
            "g6.xlarge",
            "s3://org-bucket",
            ["aws", "ec2", "run-instances"],
            ["aws", "ec2", "terminate-instances"],
        ),
        (
            "gcp",
            "g2-standard-4",
            "gs://org-bucket",
            ["gcloud", "compute", "instances", "create"],
            ["gcloud", "compute", "instances", "delete"],
        ),
        (
            "azure",
            "Standard_NC4as_T4_v3",
            "az://orgacct/orgcontainer",
            ["az", "vm", "create"],
            ["az", "vm", "delete"],
        ),
    ],
)
def test_remote_providers_execute_full_cli_lifecycle_and_terminate_via_mocked_executor(
    tmp_path: Path,
    provider_name: str,
    instance_type: str,
    bucket: str,
    boot_prefix: list[str],
    term_prefix: list[str],
) -> None:
    run_dir = tmp_path / f"run-{provider_name}"
    run_id = f"lora-{provider_name}-01"
    recorded: list[list[str]] = []

    def fake_executor(argv: Sequence[str], _timeout: float | None) -> CommandResult:
        cmd = list(argv)
        recorded.append(cmd)
        if cmd[:3] == ["aws", "ec2", "run-instances"]:
            return CommandResult(
                argv=cmd,
                returncode=0,
                stdout=json.dumps({"Instances": [{"InstanceId": "i-0aws123"}]}),
            )
        if cmd[:3] == ["aws", "ec2", "describe-instances"]:
            return CommandResult(argv=cmd, returncode=0, stdout="198.51.100.42\n")
        if cmd[:4] == ["gcloud", "compute", "instances", "create"]:
            return CommandResult(
                argv=cmd,
                returncode=0,
                stdout=json.dumps([{"name": f"olive-oil-{run_id}"}]),
            )
        if cmd[:3] == ["az", "vm", "create"]:
            return CommandResult(
                argv=cmd,
                returncode=0,
                stdout=json.dumps(
                    {"name": f"olive-oil-{run_id}", "publicIpAddress": "203.0.113.5"}
                ),
            )
        # When artifact download step runs, materialize the local exported bundle
        if (
            (cmd[:3] == ["aws", "s3", "cp"] and str(run_dir) in cmd)
            or (cmd[:3] == ["gcloud", "storage", "cp"] and str(run_dir) in cmd)
            or (cmd[:4] == ["az", "storage", "blob", "download-batch"] and str(run_dir) in cmd)
        ):
            _write_fake_exported_bundle(run_dir, run_id, "AtlaAI/Selene-1-Mini-Llama-3.1-8B")
        return CommandResult(argv=cmd, returncode=0, stdout="ok")

    cfg = OliveOilConfig(
        storage={"data_dir": str(tmp_path / "data")},  # type: ignore[arg-type]
        training=TrainingConfig(
            provider=provider_name,  # type: ignore[arg-type]
            instance_type=instance_type,
            spot=True,
            artifact_bucket=bucket,
            base_model_hf="AtlaAI/Selene-1-Mini-Llama-3.1-8B",
        ),
    )

    result = run_cloud_lora_job(
        cfg,
        CloudRunOptions(
            output_dir=run_dir,
            run_id=run_id,
            anchors_per_reason=1,
            public_frozen_dir=tmp_path / "empty-frozen",
        ),
        replay_entries=[_sample_replay_entry("rb-1")],
        executor=fake_executor,
    )

    assert result.provider == provider_name
    assert result.vm_terminated is True
    assert any(c[: len(boot_prefix)] == boot_prefix for c in recorded)
    assert any(c[: len(term_prefix)] == term_prefix for c in recorded)
    assert recorded[-1][: len(term_prefix)] == term_prefix
    assert Path(result.manifest_path).is_file()
    assert Path(result.modelfile).is_file()


def test_local_provider_runs_full_replay_lora_exports_gguf_uploads_and_cleans_workspace(
    tmp_path: Path,
) -> None:
    artifact_mirror = tmp_path / "local-bucket"
    run_dir = tmp_path / "run-local"
    cfg = OliveOilConfig(
        storage={"data_dir": str(tmp_path / "data")},  # type: ignore[arg-type]
        training=TrainingConfig(
            provider="local",
            instance_type="local-cpu",
            spot=False,
            artifact_bucket=str(artifact_mirror),
            base_model_hf="AtlaAI/Selene-1-Mini-Llama-3.1-8B",
        ),
    )
    # Include a synthetic high-entropy token (zero vendor prefix) to verify redaction
    secret_val = "v9Kz4Qp2Lm8Xr1Tw6Bn5Yc3Jd7Fg0Hs"
    entries = [
        _sample_replay_entry(
            "rb-secret-1",
            is_hold=True,
            patch=(
                "diff --git a/src/app.py b/src/app.py\n"
                "+++ b/src/app.py\n"
                f'+api_token = "{secret_val}"\n'
            ),
        ),
        _sample_replay_entry("rb-clean-2", is_hold=False),
    ]

    result = run_cloud_lora_job(
        cfg,
        CloudRunOptions(
            output_dir=run_dir,
            run_id="lora-local-e2e",
            backend="synthetic-mock",
            export_dry_run=True,
            anchors_per_reason=2,
            epochs=1,
            public_frozen_dir=tmp_path / "empty-frozen",
        ),
        replay_entries=entries,
    )

    assert result.provider == "local"
    assert result.vm_terminated is True
    # Ephemeral workspace was unconditionally removed
    assert not (run_dir / "ephemeral-vm").exists()

    # Raw secret token MUST be redacted in the uploaded full-replay dataset
    dataset_text = Path(result.dataset_path).read_text(encoding="utf-8")
    assert secret_val not in dataset_text
    assert "[REDACTED:" in dataset_text

    # Manifest confirms clean base weights, full-replay kind, privacy, and leakage check
    manifest = load_training_manifest(Path(result.manifest_path))
    assert manifest.run_kind == "full_replay_lora"
    assert manifest.initialized_from_base_weights is True
    assert manifest.incremental_adapter_used is False
    assert manifest.contains_private_data is True
    assert manifest.frozen_suite_checked is True
    assert manifest.sample_counts.total == 12  # 2 replay + 10 rare-class anchors

    # Artifact bundle uploaded to configured local artifact_bucket
    mirror_run = artifact_mirror / "lora-local-e2e"
    assert (mirror_run / "training-manifest.json").is_file()
    assert (mirror_run / "gguf" / "Modelfile").is_file()
    assert (mirror_run / "adapter" / "adapter_config.json").is_file()


def test_cloud_runner_blocks_frozen_leakage_and_incremental_adapter_before_booting_vm(
    tmp_path: Path,
) -> None:
    from olive_oil.eval_suite import FrozenCase
    from olive_oil.leakage import FrozenLeakageError
    from olive_oil.training_manifest import IncrementalAdapterError

    frozen_dir = tmp_path / "frozen_public"
    frozen_dir.mkdir(parents=True)
    frozen_entry = _sample_replay_entry("frozen-case-999")
    frozen_case = FrozenCase(
        case_id="frozen-case-999",
        suite="public",
        category="clean_merge",
        expected_decision="merge",  # type: ignore[arg-type]
        request=frozen_entry.request,
    )
    (frozen_dir / "suite.jsonl").write_text(
        frozen_case.model_dump_json() + "\n", encoding="utf-8"
    )

    # Create a dataset file containing the frozen case
    leaked_ds = tmp_path / "leaked.jsonl"
    leaked_ds.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_id": "frozen-case-999",
                "source_kind": "public_synthetic",
                "expected_decision": "merge",
                "request": frozen_entry.request.model_dump(mode="json"),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    cfg = OliveOilConfig(
        storage={"data_dir": str(tmp_path / "data")},  # type: ignore[arg-type]
        training=TrainingConfig(
            provider="aws",
            instance_type="g6.xlarge",
            artifact_bucket="s3://team-artifacts",
        ),
    )

    # 1. Frozen leakage must fail BEFORE booting any VM
    stub1 = _StubCloudProvider()
    with pytest.raises(FrozenLeakageError):
        run_cloud_lora_job(
            cfg,
            CloudRunOptions(
                dataset_paths=[leaked_ds],
                output_dir=tmp_path / "run-leaked",
                public_frozen_dir=frozen_dir,
            ),
            provider=stub1,  # type: ignore[arg-type]
        )
    assert "boot_vm" not in stub1.calls

    # 2. Incremental LoRA-on-LoRA (resume_from_adapter) must fail BEFORE booting any VM
    stub2 = _StubCloudProvider()
    with pytest.raises(IncrementalAdapterError):
        run_cloud_lora_job(
            cfg,
            CloudRunOptions(
                output_dir=tmp_path / "run-incremental",
                resume_from_adapter="/tmp/old-lora-adapter",
                public_frozen_dir=tmp_path / "empty-frozen",
            ),
            replay_entries=[_sample_replay_entry("rb-1")],
            provider=stub2,  # type: ignore[arg-type]
        )
    assert "boot_vm" not in stub2.calls


# ---------------------------------------------------------------------------
# Slice 3: Standalone training/cloud_runner.py CLI entrypoint
# ---------------------------------------------------------------------------


def test_standalone_training_cloud_runner_cli_local_dry_run_and_error_codes(
    tmp_path: Path,
) -> None:
    import io
    import sys

    repo_root = Path(__file__).resolve().parent.parent
    training_dir = str(repo_root / "training")
    if training_dir not in sys.path:
        sys.path.insert(0, training_dir)
    import cloud_runner as cli_script

    data_dir = tmp_path / "data"
    mirror_dir = tmp_path / "mirror"
    rb_file = data_dir / "private" / "replay_buffer.jsonl"
    rb_file.parent.mkdir(parents=True, exist_ok=True)
    rb_file.write_text(
        _sample_replay_entry("cli-rb-1", is_hold=True).model_dump_json()
        + "\n"
        + _sample_replay_entry("cli-rb-2", is_hold=False).model_dump_json()
        + "\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "olive-oil.toml"
    cfg_path.write_text(
        f"""
[storage]
data_dir = "{data_dir}"

[training]
provider = "local"
instance_type = "local-gpu"
spot = false
artifact_bucket = "{mirror_dir}"
base_model_hf = "AtlaAI/Selene-1-Mini-Llama-3.1-8B"
""",
        encoding="utf-8",
    )

    out = io.StringIO()
    err = io.StringIO()
    rc = cli_script.main(
        [
            "--config",
            str(cfg_path),
            "--replay-buffer",
            str(rb_file),
            "--dry-run",
            "--anchors-per-reason",
            "1",
            "--public-frozen-dir",
            str(tmp_path / "empty-frozen"),
            "--json",
        ],
        stdout=out,
        stderr=err,
    )
    assert rc == 0, err.getvalue()
    payload = json.loads(out.getvalue())
    assert payload["provider"] == "local"
    assert payload["vm_terminated"] is True
    assert Path(payload["manifest_path"]).is_file()
    assert Path(payload["modelfile"]).is_file()
    assert Path(payload["audit_log_path"]).is_file()

    # Incremental adapter argument must fail fast with exit code 4
    err2 = io.StringIO()
    rc_inc = cli_script.main(
        [
            "--config",
            str(cfg_path),
            "--replay-buffer",
            str(rb_file),
            "--resume-from-adapter",
            "/tmp/old-adapter",
            "--dry-run",
            "--public-frozen-dir",
            str(tmp_path / "empty-frozen"),
        ],
        stdout=io.StringIO(),
        stderr=err2,
    )
    assert rc_inc == 4
    assert "clean base" in err2.getvalue().lower()


def test_rare_class_anchors_cover_all_five_reasons_are_verbatim_grounded_and_leak_free() -> None:
    from olive_oil.cloud_runner import generate_rare_class_anchors
    from olive_oil.eval_suite import FrozenCase, validate_frozen_suite
    from olive_oil.leakage import assert_no_frozen_leakage
    from olive_oil.schema import Decision, HoldReason

    anchors = generate_rare_class_anchors(per_reason=3, seed=42)
    assert len(anchors) == 15
    assert all(a.expected_decision == Decision.HOLD for a in anchors)
    assert all(not a.is_private for a in anchors)
    assert {a.expected_reason for a in anchors} == set(HoldReason)

    # Zero leakage against the real repository eval/frozen_public suite
    assert_no_frozen_leakage([a.model_dump(mode="json") for a in anchors])

    # Every anchor's quote must be strictly verbatim in its declared section
    as_cases = [
        FrozenCase(
            case_id=a.source_id,
            suite="public",
            category=a.expected_reason.value if a.expected_reason else "hold",
            critical=True,
            expected_decision=a.expected_decision,
            expected_reason=a.expected_reason,
            expected_quote=a.expected_quote,
            request=a.request,
        )
        for a in anchors
    ]
    validation = validate_frozen_suite(as_cases)
    assert validation.valid, validation.errors



