"""Provider-pluggable ephemeral cloud GPU runner for full-replay LoRA training.

Supports AWS (``aws ec2`` / ``aws s3``), GCP (``gcloud compute`` / ``gcloud storage``),
Azure (``az vm`` / ``az storage``), and ``local`` execution configured solely from
``[training]`` in ``olive-oil.toml`` with zero hardcoded cloud accounts, regions,
buckets, or instance types.

Enforces the strict ephemeral lifecycle in a ``try ... finally`` block:
  1. Pre-flight clean base-weight guard + redacted Replay Buffer + synthetic rare-class
     anchors + frozen-suite leakage guard (BEFORE booting any VM).
  2. Boot ephemeral VM.
  3. Upload redacted dataset.
  4. Run full-replay ``train_lora.py`` strictly from clean base pre-trained weights.
  5. Run ``export_gguf.sh`` (merge + Q4_K_M / Q8_0 GGUF + Ollama ``Modelfile``).
  6. Upload artifact bundle (``training-manifest.json``, adapter, GGUFs, ``Modelfile``)
     to ``training.artifact_bucket`` and stage locally for ``olive-oil eval``.
  7. UNCONDITIONALLY terminate the VM in ``finally:`` with retries and audit logging
     on success, training crash, upload error, or timeout.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from olive_oil.config import OliveOilConfig
from olive_oil.judge import build_allowed_sections
from olive_oil.leakage import assert_no_frozen_leakage, build_frozen_index
from olive_oil.lora_trainer import BackendRunner, LoRATrainOptions, run_train_lora
from olive_oil.normalize import normalize_request, redact_payload, redact_request
from olive_oil.replay import (
    ReplayBufferEntry,
    load_replay_buffer,
    replay_buffer_path,
    select_training_split,
)
from olive_oil.schema import (
    CheckRequest,
    Decision,
    HoldReason,
    Quote,
    QuoteSource,
    RawJudgeVerdict,
)
from olive_oil.signals import detect_signal_hits
from olive_oil.smoke_train import (
    _build_synthetic_hold_example,
    default_export_script_path,
)
from olive_oil.training_manifest import (
    TrainingExample,
    TrainingManifest,
    load_training_examples,
    load_training_manifest,
    validate_base_model_source,
)
from olive_oil.verify import verify_verdict

__all__ = [
    "AWSCloudProvider",
    "AzureCloudProvider",
    "CloudCommandError",
    "CloudConfigError",
    "CloudJobSpec",
    "CloudProvider",
    "CloudRunOptions",
    "CloudRunResult",
    "CloudRunnerError",
    "CloudTerminationError",
    "CloudTimeoutError",
    "CommandExecutor",
    "CommandResult",
    "GCPCloudProvider",
    "LifecycleEvent",
    "LocalCloudProvider",
    "PreparedReplayDataset",
    "ProviderName",
    "VMInstance",
    "build_aws_boot_command",
    "build_aws_describe_host_command",
    "build_aws_remote_command",
    "build_aws_s3_download_command",
    "build_aws_s3_upload_command",
    "build_aws_terminate_command",
    "build_aws_wait_running_command",
    "build_azure_boot_command",
    "build_azure_remote_command",
    "build_azure_storage_download_command",
    "build_azure_storage_upload_command",
    "build_azure_terminate_command",
    "build_cloud_provider",
    "build_gcp_boot_command",
    "build_gcp_ssh_command",
    "build_gcp_storage_download_command",
    "build_gcp_storage_upload_command",
    "build_gcp_terminate_command",
    "format_cloud_run_result",
    "generate_rare_class_anchors",
    "prepare_full_replay_dataset",
    "run_cloud_lora_job",
    "subprocess_command_executor",
]

ProviderName = Literal["aws", "gcp", "azure", "local"]


class CloudRunnerError(RuntimeError):
    """Base error raised by the ephemeral cloud GPU runner."""

    def __init__(self, message: str, *, audit_log_path: str | None = None) -> None:
        super().__init__(message)
        self.audit_log_path = audit_log_path


class CloudConfigError(CloudRunnerError):
    """Raised when required cloud provider configuration is missing or invalid."""


class CloudTimeoutError(CloudRunnerError):
    """Raised when a cloud command or remote training/export step times out."""


class CloudCommandError(CloudRunnerError):
    """Raised when a cloud CLI or remote command exits with a non-zero status."""


class CloudTerminationError(CloudRunnerError):
    """Raised when unconditional VM termination fails after all configured retries."""


class CommandResult(BaseModel):
    """Captured outcome of a single CLI/subprocess invocation."""

    model_config = ConfigDict(extra="forbid")

    argv: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


CommandExecutor = Callable[[Sequence[str], float | None], CommandResult]


class VMInstance(BaseModel):
    """Metadata describing a booted ephemeral cloud (or local) VM instance."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    provider: ProviderName
    instance_type: str
    spot: bool
    host: str = ""
    region: str = ""
    zone: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class LifecycleEvent(BaseModel):
    """Structured audit event emitted across VM boot, execution, and termination."""

    model_config = ConfigDict(extra="forbid")

    ts: str
    phase: str
    status: Literal["started", "succeeded", "failed", "retrying"]
    instance_id: str | None = None
    attempt: int = Field(default=1, ge=1)
    detail: str = ""


class CloudJobSpec(BaseModel):
    """Resolved ephemeral GPU training specification derived from `[training]` config."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    provider: ProviderName
    instance_type: str
    spot: bool
    artifact_bucket: str
    base_model_hf: str
    dataset_path: Path
    run_dir: Path
    timeout_secs: int = Field(default=7200, ge=1)
    backend: Literal["hf-peft-trl", "synthetic-mock"] = "hf-peft-trl"
    export_dry_run: bool = False
    epochs: int = Field(default=3, ge=1)
    seed: int = 42
    num_ctx: int = Field(default=4096, ge=256)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    region: str = ""
    zone: str = ""
    project: str = ""
    resource_group: str = ""
    image: str = ""
    subnet_id: str = ""
    key_name: str = ""
    ssh_user: str = ""
    public_frozen_dir: Path | None = None
    private_frozen_dir: Path | None = None


class PreparedReplayDataset(BaseModel):
    """Summary of the redacted Replay Buffer + synthetic rare-class anchors dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_path: str
    replay_examples_count: int = Field(ge=0)
    synthetic_anchor_count: int = Field(ge=0)
    total_examples_count: int = Field(ge=1)
    contains_private_data: bool
    by_reason: dict[str, int] = Field(default_factory=dict)


class CloudRunResult(BaseModel):
    """Machine-readable result emitted by `run_cloud_lora_job`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    provider: ProviderName
    instance_type: str
    spot: bool
    instance_id: str
    base_model_hf: str
    artifact_bucket: str
    artifact_uri: str
    run_dir: str
    dataset_path: str
    replay_examples_count: int = Field(ge=0)
    synthetic_anchor_count: int = Field(ge=0)
    manifest_path: str
    adapter_dir: str
    gguf_dir: str
    gguf_q4_k_m: str
    gguf_q8_0: str
    modelfile: str
    vm_terminated: bool
    termination_attempts: int = Field(ge=1)
    audit_log_path: str
    lifecycle_events: list[LifecycleEvent] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CloudRunOptions:
    """User/caller options for an ephemeral full-replay LoRA training job."""

    replay_buffer_path: Path | None = None
    dataset_paths: Sequence[Path] | None = None
    output_dir: Path | None = None
    run_id: str | None = None
    provider: ProviderName | None = None
    instance_type: str | None = None
    spot: bool | None = None
    artifact_bucket: str | None = None
    base_model_hf: str | None = None
    resume_from_adapter: str | Path | None = None
    backend: Literal["hf-peft-trl", "synthetic-mock"] = "hf-peft-trl"
    export_dry_run: bool = False
    timeout_secs: int | None = None
    termination_retries: int | None = None
    termination_retry_delay_secs: float = 0.0
    anchors_per_reason: int | None = None
    epochs: int = 3
    seed: int = 42
    public_frozen_dir: Path | None = None
    private_frozen_dir: Path | None = None
    export_script: Path | None = None


class CloudProvider(Protocol):
    """Pluggable provider interface for ephemeral GPU VM lifecycle management."""

    provider_name: ProviderName

    def validate_config(self, spec: CloudJobSpec) -> None:
        """Validate provider-specific configuration before booting any VM."""
        ...

    def boot_vm(self, spec: CloudJobSpec) -> VMInstance:
        """Provision an ephemeral VM instance and return its metadata."""
        ...

    def upload_inputs(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        """Upload the redacted Replay Buffer + anchors dataset to the VM or staging bucket."""
        ...

    def run_training(self, vm: VMInstance, spec: CloudJobSpec, remote_dataset: str) -> None:
        """Run full-replay `train_lora.py` strictly from clean base pre-trained weights."""
        ...

    def run_export(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        """Run `export_gguf.sh` to merge, quantize GGUFs, and build the Ollama Modelfile."""
        ...

    def upload_artifacts(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        """Upload artifacts to `artifact_bucket`, stage locally in `spec.run_dir`, return URI."""
        ...

    def terminate_vm(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        """Unconditionally terminate/delete the ephemeral VM instance."""
        ...


def subprocess_command_executor(
    argv: Sequence[str],
    timeout_secs: float | None = None,
) -> CommandResult:
    """Execute a CLI command via `subprocess.run`, honoring timeout cleanly."""
    cmd = list(argv)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_secs,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (
            exc.stdout or ""
        )
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (
            exc.stderr or ""
        )
        return CommandResult(
            argv=cmd,
            returncode=124,
            stdout=out,
            stderr=err or f"Command timed out after {timeout_secs}s",
            timed_out=True,
        )
    except FileNotFoundError as exc:
        return CommandResult(
            argv=cmd,
            returncode=127,
            stdout="",
            stderr=str(exc),
            timed_out=False,
        )

    return CommandResult(
        argv=cmd,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        timed_out=False,
    )


def _run_checked_command(
    executor: CommandExecutor,
    argv: Sequence[str],
    *,
    timeout_secs: float | None,
    step_name: str,
) -> CommandResult:
    result = executor(argv, timeout_secs)
    if result.timed_out:
        raise CloudTimeoutError(
            f"Cloud step '{step_name}' timed out after {timeout_secs}s: "
            f"{result.stderr.strip() or 'timeout'}"
        )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip() or f"exit {result.returncode}"
        raise CloudCommandError(
            f"Cloud step '{step_name}' failed (exit {result.returncode}): {detail}"
        )
    return result


def _sanitize_vm_name(run_id: str) -> str:
    cleaned = re.sub(r"[^a-z0-9-]+", "-", run_id.lower()).strip("-")
    if not cleaned:
        cleaned = "run"
    name = f"olive-oil-{cleaned}"
    return name[:60].rstrip("-")


def _join_uri(base_uri: str, suffix: str) -> str:
    return f"{base_uri.rstrip('/')}/{suffix.lstrip('/')}"


def _parse_azure_bucket_uri(uri: str) -> tuple[str, str, str]:
    """Parse `az://<account>/<container>[/prefix]` or Azure Blob HTTPS URL."""
    cleaned = uri.strip()
    if cleaned.startswith("az://"):
        parsed = urlparse(cleaned)
        account = parsed.netloc.strip()
        parts = [p for p in parsed.path.split("/") if p]
        if not account or not parts:
            raise CloudConfigError(
                f"Invalid Azure artifact_bucket '{uri}': expected 'az://<account>/<container>[/prefix]'"
            )
        container = parts[0]
        prefix = "/".join(parts[1:])
        return account, container, prefix

    if cleaned.startswith("https://"):
        parsed = urlparse(cleaned)
        host = parsed.netloc.strip()
        parts = [p for p in parsed.path.split("/") if p]
        if ".blob.core.windows.net" not in host or not parts:
            raise CloudConfigError(
                f"Invalid Azure artifact_bucket '{uri}': expected "
                "'az://<account>/<container>' or 'https://<account>.blob.core.windows.net/<container>'"
            )
        account = host.split(".blob.core.windows.net", 1)[0]
        container = parts[0]
        prefix = "/".join(parts[1:])
        return account, container, prefix

    raise CloudConfigError(
        f"Invalid Azure artifact_bucket '{uri}': expected 'az://...' or Azure Blob HTTPS URL"
    )


def _build_remote_train_shell_cmd(spec: CloudJobSpec, remote_dataset: str) -> str:
    """Build the remote shell command invoking full-replay `training/train_lora.py`."""
    parts = [
        "python3",
        "training/train_lora.py",
        "--dataset",
        remote_dataset,
        "--output-dir",
        f"/tmp/olive-oil/{spec.run_id}",
        "--base-model-hf",
        spec.base_model_hf,
        "--run-kind",
        "full_replay_lora",
        "--run-id",
        spec.run_id,
        "--backend",
        spec.backend,
        "--contains-private-data",
        "--epochs",
        str(spec.epochs),
        "--seed",
        str(spec.seed),
    ]
    return " ".join(shlex.quote(p) for p in parts)


def _build_remote_export_shell_cmd(spec: CloudJobSpec) -> str:
    """Build the remote shell command invoking `training/export_gguf.sh`."""
    remote_run_dir = f"/tmp/olive-oil/{spec.run_id}"
    parts = [
        "bash",
        "training/export_gguf.sh",
        "--adapter-dir",
        f"{remote_run_dir}/adapter",
        "--output-dir",
        remote_run_dir,
        "--manifest",
        f"{remote_run_dir}/training-manifest.json",
        "--model-name",
        f"olive-oil-{spec.run_id}",
        "--quant-types",
        "Q4_K_M,Q8_0",
        "--num-ctx",
        str(spec.num_ctx),
        "--temperature",
        str(spec.temperature),
    ]
    if spec.export_dry_run or spec.backend == "synthetic-mock":
        parts.append("--dry-run")
    return " ".join(shlex.quote(p) for p in parts)


# ---------------------------------------------------------------------------
# AWS command builders & provider (`aws ec2` / `aws s3`)
# ---------------------------------------------------------------------------


def build_aws_boot_command(spec: CloudJobSpec) -> list[str]:
    """Build the `aws ec2 run-instances` command solely from user config."""
    cmd = [
        "aws",
        "ec2",
        "run-instances",
        "--instance-type",
        spec.instance_type,
        "--count",
        "1",
        "--tag-specifications",
        (
            "ResourceType=instance,"
            f"Tags=[{{Key=Name,Value={_sanitize_vm_name(spec.run_id)}}},"
            f"{{Key=olive-oil-run-id,Value={spec.run_id}}}]"
        ),
        "--output",
        "json",
    ]
    if spec.spot:
        cmd.extend(
            [
                "--instance-market-options",
                "MarketType=spot,SpotOptions={SpotInstanceType=one-time,"
                "InstanceInterruptionBehavior=terminate}",
            ]
        )
    if spec.image:
        cmd.extend(["--image-id", spec.image])
    if spec.subnet_id:
        cmd.extend(["--subnet-id", spec.subnet_id])
    if spec.key_name:
        cmd.extend(["--key-name", spec.key_name])
    if spec.region:
        cmd.extend(["--region", spec.region])
    return cmd


def build_aws_wait_running_command(vm: VMInstance, spec: CloudJobSpec) -> list[str]:
    cmd = ["aws", "ec2", "wait", "instance-running", "--instance-ids", vm.instance_id]
    if spec.region:
        cmd.extend(["--region", spec.region])
    return cmd


def build_aws_describe_host_command(vm: VMInstance, spec: CloudJobSpec) -> list[str]:
    cmd = [
        "aws",
        "ec2",
        "describe-instances",
        "--instance-ids",
        vm.instance_id,
        "--query",
        "Reservations[0].Instances[0].PublicIpAddress",
        "--output",
        "text",
    ]
    if spec.region:
        cmd.extend(["--region", spec.region])
    return cmd


def build_aws_s3_upload_command(
    local_path: Path | str,
    s3_uri: str,
    *,
    region: str = "",
    recursive: bool = False,
) -> list[str]:
    cmd = ["aws", "s3", "cp", str(local_path), s3_uri]
    if recursive:
        cmd.append("--recursive")
    if region:
        cmd.extend(["--region", region])
    return cmd


def build_aws_s3_download_command(
    s3_uri: str,
    local_path: Path | str,
    *,
    region: str = "",
    recursive: bool = False,
) -> list[str]:
    cmd = ["aws", "s3", "cp", s3_uri, str(local_path)]
    if recursive:
        cmd.append("--recursive")
    if region:
        cmd.extend(["--region", region])
    return cmd


def build_aws_remote_command(vm: VMInstance, spec: CloudJobSpec, shell_cmd: str) -> list[str]:
    target = f"{spec.ssh_user}@{vm.host}" if spec.ssh_user else (vm.host or vm.instance_id)
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        target,
        shell_cmd,
    ]


def build_aws_terminate_command(vm: VMInstance, spec: CloudJobSpec) -> list[str]:
    cmd = ["aws", "ec2", "terminate-instances", "--instance-ids", vm.instance_id]
    if spec.region:
        cmd.extend(["--region", spec.region])
    return cmd


class AWSCloudProvider:
    """Ephemeral GPU orchestrator backed by `aws ec2` and `aws s3`."""

    provider_name: ProviderName = "aws"

    def __init__(
        self,
        config: OliveOilConfig,
        *,
        executor: CommandExecutor | None = None,
    ) -> None:
        self._config = config
        self._executor = executor or subprocess_command_executor

    def validate_config(self, spec: CloudJobSpec) -> None:
        if not spec.instance_type.strip():
            raise CloudConfigError("AWS provider requires non-empty training.instance_type")
        bucket = spec.artifact_bucket.strip()
        if not bucket or not bucket.startswith("s3://") or len(bucket) <= len("s3://"):
            raise CloudConfigError(
                "AWS provider requires training.artifact_bucket to be an 's3://<bucket>' URI"
            )

    def boot_vm(self, spec: CloudJobSpec) -> VMInstance:
        res = _run_checked_command(
            self._executor,
            build_aws_boot_command(spec),
            timeout_secs=spec.timeout_secs,
            step_name="aws_boot_vm",
        )
        instance_id = ""
        try:
            parsed = json.loads(res.stdout)
            instances = parsed.get("Instances") if isinstance(parsed, dict) else None
            if isinstance(instances, list) and instances:
                instance_id = str(instances[0].get("InstanceId", "")).strip()
        except ValueError:
            instance_id = res.stdout.strip()

        if not instance_id:
            raise CloudCommandError(
                "aws ec2 run-instances returned no InstanceId in response output"
            )

        vm = VMInstance(
            instance_id=instance_id,
            provider="aws",
            instance_type=spec.instance_type,
            spot=spec.spot,
            region=spec.region,
        )
        try:
            _run_checked_command(
                self._executor,
                build_aws_wait_running_command(vm, spec),
                timeout_secs=spec.timeout_secs,
                step_name="aws_wait_running",
            )
            host_res = _run_checked_command(
                self._executor,
                build_aws_describe_host_command(vm, spec),
                timeout_secs=spec.timeout_secs,
                step_name="aws_describe_host",
            )
        except BaseException:
            # Ensure a freshly provisioned EC2 instance is never leaked if wait/describe fails.
            with contextlib.suppress(BaseException):
                self.terminate_vm(vm, spec)
            raise
        host = host_res.stdout.strip()
        return vm.model_copy(update={"host": host if host and host != "None" else ""})

    def upload_inputs(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        s3_dataset_uri = _join_uri(
            spec.artifact_bucket,
            f"inputs/{spec.run_id}/{spec.dataset_path.name}",
        )
        _run_checked_command(
            self._executor,
            build_aws_s3_upload_command(
                spec.dataset_path,
                s3_dataset_uri,
                region=spec.region,
                recursive=False,
            ),
            timeout_secs=spec.timeout_secs,
            step_name="aws_upload_dataset_s3",
        )
        remote_dataset = f"/tmp/olive-oil/{spec.run_id}/{spec.dataset_path.name}"
        dl_cmd = " ".join(
            shlex.quote(p)
            for p in build_aws_s3_download_command(
                s3_dataset_uri,
                remote_dataset,
                region=spec.region,
            )
        )
        mkdir_and_dl = f"mkdir -p {shlex.quote(f'/tmp/olive-oil/{spec.run_id}')} && {dl_cmd}"
        _run_checked_command(
            self._executor,
            build_aws_remote_command(vm, spec, mkdir_and_dl),
            timeout_secs=spec.timeout_secs,
            step_name="aws_stage_dataset_vm",
        )
        return remote_dataset

    def run_training(self, vm: VMInstance, spec: CloudJobSpec, remote_dataset: str) -> None:
        _run_checked_command(
            self._executor,
            build_aws_remote_command(vm, spec, _build_remote_train_shell_cmd(spec, remote_dataset)),
            timeout_secs=spec.timeout_secs,
            step_name="aws_run_training",
        )

    def run_export(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        _run_checked_command(
            self._executor,
            build_aws_remote_command(vm, spec, _build_remote_export_shell_cmd(spec)),
            timeout_secs=spec.timeout_secs,
            step_name="aws_run_export",
        )

    def upload_artifacts(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        artifact_uri = _join_uri(spec.artifact_bucket, f"runs/{spec.run_id}")
        remote_run_dir = f"/tmp/olive-oil/{spec.run_id}"
        remote_upload = " ".join(
            shlex.quote(p)
            for p in build_aws_s3_upload_command(
                remote_run_dir,
                artifact_uri,
                region=spec.region,
                recursive=True,
            )
        )
        _run_checked_command(
            self._executor,
            build_aws_remote_command(vm, spec, remote_upload),
            timeout_secs=spec.timeout_secs,
            step_name="aws_upload_artifacts",
        )
        _run_checked_command(
            self._executor,
            build_aws_s3_download_command(
                artifact_uri,
                spec.run_dir,
                region=spec.region,
                recursive=True,
            ),
            timeout_secs=spec.timeout_secs,
            step_name="aws_download_artifacts",
        )
        return artifact_uri

    def terminate_vm(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        _run_checked_command(
            self._executor,
            build_aws_terminate_command(vm, spec),
            timeout_secs=min(spec.timeout_secs, 300),
            step_name="aws_terminate_vm",
        )


# ---------------------------------------------------------------------------
# GCP command builders & provider (`gcloud compute` / `gcloud storage`)
# ---------------------------------------------------------------------------


def build_gcp_boot_command(spec: CloudJobSpec) -> list[str]:
    """Build the `gcloud compute instances create` command solely from user config."""
    vm_name = _sanitize_vm_name(spec.run_id)
    cmd = [
        "gcloud",
        "compute",
        "instances",
        "create",
        vm_name,
        f"--machine-type={spec.instance_type}",
        f"--labels=olive-oil-run-id={_sanitize_vm_name(spec.run_id)}",
        "--format=json",
    ]
    if spec.spot:
        cmd.extend(["--provisioning-model=SPOT", "--instance-termination-action=DELETE"])
    if spec.zone:
        cmd.append(f"--zone={spec.zone}")
    if spec.project:
        cmd.append(f"--project={spec.project}")
    if spec.image:
        cmd.append(f"--image={spec.image}")
    return cmd


def build_gcp_storage_upload_command(
    local_path: Path | str,
    gcs_uri: str,
    *,
    recursive: bool = False,
) -> list[str]:
    cmd = ["gcloud", "storage", "cp"]
    if recursive:
        cmd.append("--recursive")
    cmd.extend([str(local_path), gcs_uri])
    return cmd


def build_gcp_storage_download_command(
    gcs_uri: str,
    local_path: Path | str,
    *,
    recursive: bool = False,
) -> list[str]:
    cmd = ["gcloud", "storage", "cp"]
    if recursive:
        cmd.append("--recursive")
    cmd.extend([gcs_uri, str(local_path)])
    return cmd


def build_gcp_ssh_command(vm: VMInstance, spec: CloudJobSpec, shell_cmd: str) -> list[str]:
    cmd = ["gcloud", "compute", "ssh", vm.instance_id]
    if spec.zone:
        cmd.append(f"--zone={spec.zone}")
    if spec.project:
        cmd.append(f"--project={spec.project}")
    cmd.extend(["--command", shell_cmd])
    return cmd


def build_gcp_terminate_command(vm: VMInstance, spec: CloudJobSpec) -> list[str]:
    cmd = ["gcloud", "compute", "instances", "delete", vm.instance_id, "--quiet"]
    if spec.zone:
        cmd.append(f"--zone={spec.zone}")
    if spec.project:
        cmd.append(f"--project={spec.project}")
    return cmd


class GCPCloudProvider:
    """Ephemeral GPU orchestrator backed by `gcloud compute` and `gcloud storage`."""

    provider_name: ProviderName = "gcp"

    def __init__(
        self,
        config: OliveOilConfig,
        *,
        executor: CommandExecutor | None = None,
    ) -> None:
        self._config = config
        self._executor = executor or subprocess_command_executor

    def validate_config(self, spec: CloudJobSpec) -> None:
        if not spec.instance_type.strip():
            raise CloudConfigError("GCP provider requires non-empty training.instance_type")
        bucket = spec.artifact_bucket.strip()
        if not bucket or not bucket.startswith("gs://") or len(bucket) <= len("gs://"):
            raise CloudConfigError(
                "GCP provider requires training.artifact_bucket to be a 'gs://<bucket>' URI"
            )

    def boot_vm(self, spec: CloudJobSpec) -> VMInstance:
        res = _run_checked_command(
            self._executor,
            build_gcp_boot_command(spec),
            timeout_secs=spec.timeout_secs,
            step_name="gcp_boot_vm",
        )
        instance_id = _sanitize_vm_name(spec.run_id)
        try:
            parsed = json.loads(res.stdout)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                name = str(parsed[0].get("name", "")).strip()
                if name:
                    instance_id = name
            elif isinstance(parsed, dict) and parsed.get("name"):
                instance_id = str(parsed["name"]).strip()
        except ValueError:
            pass

        return VMInstance(
            instance_id=instance_id,
            provider="gcp",
            instance_type=spec.instance_type,
            spot=spec.spot,
            zone=spec.zone,
            region=spec.region,
        )

    def upload_inputs(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        gcs_dataset_uri = _join_uri(
            spec.artifact_bucket,
            f"inputs/{spec.run_id}/{spec.dataset_path.name}",
        )
        _run_checked_command(
            self._executor,
            build_gcp_storage_upload_command(spec.dataset_path, gcs_dataset_uri, recursive=False),
            timeout_secs=spec.timeout_secs,
            step_name="gcp_upload_dataset_gcs",
        )
        remote_dataset = f"/tmp/olive-oil/{spec.run_id}/{spec.dataset_path.name}"
        dl_cmd = " ".join(
            shlex.quote(p)
            for p in build_gcp_storage_download_command(gcs_dataset_uri, remote_dataset)
        )
        mkdir_and_dl = f"mkdir -p {shlex.quote(f'/tmp/olive-oil/{spec.run_id}')} && {dl_cmd}"
        _run_checked_command(
            self._executor,
            build_gcp_ssh_command(vm, spec, mkdir_and_dl),
            timeout_secs=spec.timeout_secs,
            step_name="gcp_stage_dataset_vm",
        )
        return remote_dataset

    def run_training(self, vm: VMInstance, spec: CloudJobSpec, remote_dataset: str) -> None:
        _run_checked_command(
            self._executor,
            build_gcp_ssh_command(vm, spec, _build_remote_train_shell_cmd(spec, remote_dataset)),
            timeout_secs=spec.timeout_secs,
            step_name="gcp_run_training",
        )

    def run_export(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        _run_checked_command(
            self._executor,
            build_gcp_ssh_command(vm, spec, _build_remote_export_shell_cmd(spec)),
            timeout_secs=spec.timeout_secs,
            step_name="gcp_run_export",
        )

    def upload_artifacts(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        artifact_uri = _join_uri(spec.artifact_bucket, f"runs/{spec.run_id}")
        remote_run_dir = f"/tmp/olive-oil/{spec.run_id}"
        remote_upload = " ".join(
            shlex.quote(p)
            for p in build_gcp_storage_upload_command(
                remote_run_dir,
                artifact_uri,
                recursive=True,
            )
        )
        _run_checked_command(
            self._executor,
            build_gcp_ssh_command(vm, spec, remote_upload),
            timeout_secs=spec.timeout_secs,
            step_name="gcp_upload_artifacts",
        )
        _run_checked_command(
            self._executor,
            build_gcp_storage_download_command(artifact_uri, spec.run_dir, recursive=True),
            timeout_secs=spec.timeout_secs,
            step_name="gcp_download_artifacts",
        )
        return artifact_uri

    def terminate_vm(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        _run_checked_command(
            self._executor,
            build_gcp_terminate_command(vm, spec),
            timeout_secs=min(spec.timeout_secs, 300),
            step_name="gcp_terminate_vm",
        )


# ---------------------------------------------------------------------------
# Azure command builders & provider (`az vm` / `az storage`)
# ---------------------------------------------------------------------------


def build_azure_boot_command(spec: CloudJobSpec) -> list[str]:
    """Build the `az vm create` command solely from user config."""
    vm_name = _sanitize_vm_name(spec.run_id)
    cmd = [
        "az",
        "vm",
        "create",
        "--name",
        vm_name,
        "--size",
        spec.instance_type,
        "--tags",
        f"olive-oil-run-id={spec.run_id}",
        "--output",
        "json",
    ]
    if spec.resource_group:
        cmd.extend(["--resource-group", spec.resource_group])
    if spec.region:
        cmd.extend(["--location", spec.region])
    if spec.image:
        cmd.extend(["--image", spec.image])
    if spec.spot:
        cmd.extend(["--priority", "Spot", "--eviction-policy", "Delete", "--max-price", "-1"])
    return cmd


def build_azure_storage_upload_command(
    local_path: Path | str,
    azure_uri: str,
) -> list[str]:
    account, container, prefix = _parse_azure_bucket_uri(azure_uri)
    cmd = [
        "az",
        "storage",
        "blob",
        "upload-batch",
        "--account-name",
        account,
        "--destination",
        container,
        "--source",
        str(local_path),
        "--auth-mode",
        "login",
    ]
    if prefix:
        cmd.extend(["--destination-path", prefix])
    return cmd


def build_azure_storage_download_command(
    azure_uri: str,
    local_path: Path | str,
) -> list[str]:
    account, container, prefix = _parse_azure_bucket_uri(azure_uri)
    cmd = [
        "az",
        "storage",
        "blob",
        "download-batch",
        "--account-name",
        account,
        "--source",
        container,
        "--destination",
        str(local_path),
        "--auth-mode",
        "login",
    ]
    if prefix:
        cmd.extend(["--pattern", f"{prefix}/*"])
    return cmd


def build_azure_remote_command(vm: VMInstance, spec: CloudJobSpec, shell_cmd: str) -> list[str]:
    cmd = [
        "az",
        "vm",
        "run-command",
        "invoke",
        "--name",
        vm.instance_id,
        "--command-id",
        "RunShellScript",
        "--scripts",
        shell_cmd,
    ]
    if spec.resource_group:
        cmd.extend(["--resource-group", spec.resource_group])
    return cmd


def build_azure_terminate_command(vm: VMInstance, spec: CloudJobSpec) -> list[str]:
    cmd = [
        "az",
        "vm",
        "delete",
        "--name",
        vm.instance_id,
        "--yes",
        "--force-deletion",
        "true",
    ]
    if spec.resource_group:
        cmd.extend(["--resource-group", spec.resource_group])
    return cmd


class AzureCloudProvider:
    """Ephemeral GPU orchestrator backed by `az vm` and `az storage`."""

    provider_name: ProviderName = "azure"

    def __init__(
        self,
        config: OliveOilConfig,
        *,
        executor: CommandExecutor | None = None,
    ) -> None:
        self._config = config
        self._executor = executor or subprocess_command_executor

    def validate_config(self, spec: CloudJobSpec) -> None:
        if not spec.instance_type.strip():
            raise CloudConfigError("Azure provider requires non-empty training.instance_type")
        _parse_azure_bucket_uri(spec.artifact_bucket)

    def boot_vm(self, spec: CloudJobSpec) -> VMInstance:
        res = _run_checked_command(
            self._executor,
            build_azure_boot_command(spec),
            timeout_secs=spec.timeout_secs,
            step_name="azure_boot_vm",
        )
        instance_id = _sanitize_vm_name(spec.run_id)
        host = ""
        try:
            parsed = json.loads(res.stdout)
            if isinstance(parsed, dict):
                if parsed.get("name"):
                    instance_id = str(parsed["name"]).strip()
                elif parsed.get("id"):
                    instance_id = str(parsed["id"]).strip().rsplit("/", 1)[-1]
                host = str(parsed.get("publicIpAddress", "")).strip()
        except ValueError:
            pass

        return VMInstance(
            instance_id=instance_id,
            provider="azure",
            instance_type=spec.instance_type,
            spot=spec.spot,
            host=host,
            region=spec.region,
        )

    def upload_inputs(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        azure_input_uri = _join_uri(spec.artifact_bucket, f"inputs/{spec.run_id}")
        _run_checked_command(
            self._executor,
            build_azure_storage_upload_command(spec.dataset_path.parent, azure_input_uri),
            timeout_secs=spec.timeout_secs,
            step_name="azure_upload_dataset",
        )
        remote_dir = f"/tmp/olive-oil/{spec.run_id}"
        dl_cmd = " ".join(
            shlex.quote(p)
            for p in build_azure_storage_download_command(azure_input_uri, remote_dir)
        )
        mkdir_and_dl = f"mkdir -p {shlex.quote(remote_dir)} && {dl_cmd}"
        _run_checked_command(
            self._executor,
            build_azure_remote_command(vm, spec, mkdir_and_dl),
            timeout_secs=spec.timeout_secs,
            step_name="azure_stage_dataset_vm",
        )
        return f"{remote_dir}/{spec.dataset_path.name}"

    def run_training(self, vm: VMInstance, spec: CloudJobSpec, remote_dataset: str) -> None:
        _run_checked_command(
            self._executor,
            build_azure_remote_command(
                vm, spec, _build_remote_train_shell_cmd(spec, remote_dataset)
            ),
            timeout_secs=spec.timeout_secs,
            step_name="azure_run_training",
        )

    def run_export(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        _run_checked_command(
            self._executor,
            build_azure_remote_command(vm, spec, _build_remote_export_shell_cmd(spec)),
            timeout_secs=spec.timeout_secs,
            step_name="azure_run_export",
        )

    def upload_artifacts(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        artifact_uri = _join_uri(spec.artifact_bucket, f"runs/{spec.run_id}")
        remote_run_dir = f"/tmp/olive-oil/{spec.run_id}"
        remote_upload = " ".join(
            shlex.quote(p) for p in build_azure_storage_upload_command(remote_run_dir, artifact_uri)
        )
        _run_checked_command(
            self._executor,
            build_azure_remote_command(vm, spec, remote_upload),
            timeout_secs=spec.timeout_secs,
            step_name="azure_upload_artifacts",
        )
        _run_checked_command(
            self._executor,
            build_azure_storage_download_command(artifact_uri, spec.run_dir),
            timeout_secs=spec.timeout_secs,
            step_name="azure_download_artifacts",
        )
        return artifact_uri

    def terminate_vm(self, vm: VMInstance, spec: CloudJobSpec) -> None:
        _run_checked_command(
            self._executor,
            build_azure_terminate_command(vm, spec),
            timeout_secs=min(spec.timeout_secs, 300),
            step_name="azure_terminate_vm",
        )


# ---------------------------------------------------------------------------
# Local ephemeral provider (runs train_lora + export_gguf.sh locally & cleans up)
# ---------------------------------------------------------------------------


class LocalCloudProvider:
    """Local execution provider implementing the exact same ephemeral lifecycle."""

    provider_name: ProviderName = "local"

    def __init__(
        self,
        config: OliveOilConfig,
        *,
        backend_runner: BackendRunner | None = None,
        export_script: Path | None = None,
    ) -> None:
        self._config = config
        self._backend_runner = backend_runner
        self._export_script = export_script

    def validate_config(self, spec: CloudJobSpec) -> None:
        if not spec.base_model_hf.strip():
            raise CloudConfigError("Local provider requires non-empty training.base_model_hf")

    def boot_vm(self, spec: CloudJobSpec) -> VMInstance:
        workspace = (spec.run_dir / "ephemeral-vm").resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        return VMInstance(
            instance_id=f"local-{spec.run_id}",
            provider="local",
            instance_type=spec.instance_type or "local",
            spot=spec.spot,
            host="127.0.0.1",
            metadata={"workspace": str(workspace)},
        )

    def upload_inputs(self, vm: VMInstance, spec: CloudJobSpec) -> str:
        workspace = Path(str(vm.metadata["workspace"]))
        staged_dataset = workspace / spec.dataset_path.name
        shutil.copy2(spec.dataset_path, staged_dataset)
        return str(staged_dataset)

    def run_training(self, vm: VMInstance, spec: CloudJobSpec, remote_dataset: str) -> None:
        run_train_lora(
            self._config,
            LoRATrainOptions(
                dataset_paths=[Path(remote_dataset)],
                output_dir=spec.run_dir,
                base_model_hf=spec.base_model_hf,
                run_kind="full_replay_lora",
                run_id=spec.run_id,
                backend=spec.backend,
                public_frozen_dir=spec.public_frozen_dir,
                private_frozen_dir=spec.private_frozen_dir,
                epochs=spec.epochs,
                seed=spec.seed,
            ),
            backend_runner=self._backend_runner,
        )

    def run_export(self, _vm: VMInstance, spec: CloudJobSpec) -> None:
        export_script = (
            Path(self._export_script).expanduser().resolve()
            if self._export_script is not None
            else default_export_script_path()
        )
        bash_bin = shutil.which("bash") or "bash"
        model_prefix = f"olive-oil-{spec.run_id}"
        export_cmd = [
            bash_bin,
            str(export_script),
            "--adapter-dir",
            str(spec.run_dir / "adapter"),
            "--output-dir",
            str(spec.run_dir),
            "--manifest",
            str(spec.run_dir / "training-manifest.json"),
            "--model-name",
            model_prefix,
            "--quant-types",
            "Q4_K_M,Q8_0",
            "--num-ctx",
            str(spec.num_ctx),
            "--temperature",
            str(spec.temperature),
            "--python",
            sys.executable,
        ]
        if spec.export_dry_run or spec.backend == "synthetic-mock":
            export_cmd.append("--dry-run")

        result = subprocess_command_executor(export_cmd, timeout_secs=spec.timeout_secs)
        if result.timed_out:
            raise CloudTimeoutError(
                f"export_gguf.sh timed out after {spec.timeout_secs}s"
            )
        if result.returncode != 0:
            raise CloudCommandError(
                f"export_gguf.sh failed (exit {result.returncode}): {result.stderr.strip()}"
            )

    def upload_artifacts(self, _vm: VMInstance, spec: CloudJobSpec) -> str:
        bucket = spec.artifact_bucket.strip()
        if bucket.startswith("file://"):
            dest_root = Path(urlparse(bucket).path).expanduser().resolve() / spec.run_id
        elif bucket and "://" not in bucket:
            dest_root = Path(bucket).expanduser().resolve() / spec.run_id
        else:
            dest_root = (spec.run_dir / "artifact-bundle").resolve()

        dest_root.mkdir(parents=True, exist_ok=True)
        manifest_src = spec.run_dir / "training-manifest.json"
        if manifest_src.is_file():
            shutil.copy2(manifest_src, dest_root / "training-manifest.json")

        for subdir in ("adapter", "gguf", "merged"):
            src_dir = spec.run_dir / subdir
            if src_dir.is_dir():
                dst_dir = dest_root / subdir
                if dst_dir.exists():
                    shutil.rmtree(dst_dir)
                shutil.copytree(src_dir, dst_dir)

        return str(dest_root)

    def terminate_vm(self, vm: VMInstance, _spec: CloudJobSpec) -> None:
        workspace = Path(str(vm.metadata.get("workspace", "")))
        if workspace and workspace.exists():
            shutil.rmtree(workspace)


def build_cloud_provider(
    provider_name: ProviderName,
    *,
    config: OliveOilConfig,
    executor: CommandExecutor | None = None,
    backend_runner: BackendRunner | None = None,
    export_script: Path | None = None,
) -> CloudProvider:
    """Instantiate the configured cloud GPU provider."""
    if provider_name == "aws":
        return AWSCloudProvider(config, executor=executor)
    if provider_name == "gcp":
        return GCPCloudProvider(config, executor=executor)
    if provider_name == "azure":
        return AzureCloudProvider(config, executor=executor)
    if provider_name == "local":
        return LocalCloudProvider(
            config,
            backend_runner=backend_runner,
            export_script=export_script,
        )
    raise CloudConfigError(f"Unsupported cloud training provider: {provider_name!r}")


# ---------------------------------------------------------------------------
# Full-replay dataset builder (redacted Replay Buffer + rare-class anchors)
# ---------------------------------------------------------------------------


def generate_rare_class_anchors(
    *,
    per_reason: int = 4,
    seed: int = 42,
) -> list[TrainingExample]:
    """Generate deterministic non-frozen synthetic anchors covering all 5 HoldReason classes."""
    if per_reason < 0:
        raise ValueError(f"per_reason must be >= 0, got {per_reason}")
    if per_reason == 0:
        return []

    anchors: list[TrainingExample] = []
    idx_base = 1000 + (abs(seed) % 500) * 10
    for r_idx, reason in enumerate(HoldReason):
        for copy_idx in range(per_reason):
            seq = idx_base + r_idx * 100 + copy_idx + 1
            base_ex = _build_synthetic_hold_example(seq, reason)
            anchor_id = f"rare-anchor-{reason.value}-{copy_idx + 1:02d}-s{seed}"
            updated_req = base_ex.request.model_copy(
                update={"source_id": anchor_id, "caller": "rare-class-anchor-generator"}
            )
            anchors.append(
                base_ex.model_copy(
                    update={
                        "source_id": anchor_id,
                        "tags": ["synthetic", "rare-class-anchor", reason.value],
                        "request": updated_req,
                    }
                )
            )
    return anchors


def _ensure_grounded_hold_fields(
    redacted_req: CheckRequest,
    entry: ReplayBufferEntry,
    config: OliveOilConfig,
) -> tuple[HoldReason, Quote]:
    reason = entry.expected_reason or HoldReason.OFF_REQUEST
    effective = config.for_repo(redacted_req.repo)
    raw_sections = build_allowed_sections(redacted_req)
    hits = detect_signal_hits(redacted_req, effective)
    normalized = normalize_request(
        redacted_req,
        [h.to_signal() for h in hits],
        effective,
        signal_hits=hits,
    )
    norm_sections = normalized.allowed_sections
    strict_cfg = effective.verifier.model_copy(update={"allow_cross_source_rescue": False})

    candidates: list[Quote] = []
    if entry.expected_quote is not None:
        redacted_q: Quote = redact_payload(entry.expected_quote, config, repo=redacted_req.repo)
        candidates.append(redacted_q)

    for hit in hits:
        try:
            src = QuoteSource(hit.source)
        except ValueError:
            continue
        for text in (hit.line.strip(), hit.match.strip()):
            if text:
                candidates.append(Quote(source=src, text=text[:200].strip()))

    min_chars = effective.verifier.min_quote_chars
    for src in (
        QuoteSource.REVIEW,
        QuoteSource.DIFF,
        QuoteSource.REQUEST,
        QuoteSource.VERIFY,
        QuoteSource.CHOICES,
    ):
        section_text = norm_sections.get(src, "")
        for line in section_text.splitlines():
            cleaned = line.strip()
            if len(cleaned) >= min_chars and cleaned not in {"verdict: approve", "(none)"}:
                candidates.append(Quote(source=src, text=cleaned[:200].strip()))
        stripped = section_text.strip()
        if len(stripped) >= min_chars:
            candidates.append(Quote(source=src, text=stripped[:200].strip()))

    for cand in candidates:
        raw_v = RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=reason,
            quote_source=cand.source,
            quote_text=cand.text,
            confidence=1.0,
        )
        if (
            verify_verdict(raw_v, raw_sections, strict_cfg).valid
            and verify_verdict(raw_v, norm_sections, strict_cfg).valid
        ):
            return reason, cand

    fallback_text = redacted_req.request.strip() or redacted_req.source_id
    return reason, Quote(source=QuoteSource.REQUEST, text=fallback_text)


def _replay_entry_to_training_example(
    entry: ReplayBufferEntry,
    config: OliveOilConfig,
) -> TrainingExample:
    # Defense-in-depth redaction before any cloud upload or training persistence
    redacted_req = redact_request(entry.request, config)
    if entry.label == Decision.HOLD:
        reason, quote = _ensure_grounded_hold_fields(redacted_req, entry, config)
        return TrainingExample(
            schema_version=1,
            source_id=entry.source_id,
            source_kind="private_ledger",
            contains_private_data=True,
            expected_decision=Decision.HOLD,
            expected_reason=reason,
            expected_quote=quote,
            weight=entry.weight,
            tags=list(entry.tags),
            request=redacted_req,
        )

    return TrainingExample(
        schema_version=1,
        source_id=entry.source_id,
        source_kind="private_ledger",
        contains_private_data=True,
        expected_decision=Decision.MERGE,
        expected_reason=None,
        expected_quote=None,
        weight=entry.weight,
        tags=list(entry.tags),
        request=redacted_req,
    )


def prepare_full_replay_dataset(
    config: OliveOilConfig,
    *,
    output_path: Path,
    replay_entries: Sequence[ReplayBufferEntry] | None = None,
    replay_path: Path | None = None,
    dataset_paths: Sequence[Path] | None = None,
    anchors_per_reason: int | None = None,
    public_frozen_dir: Path | None = None,
    private_frozen_dir: Path | None = None,
    seed: int = 42,
) -> PreparedReplayDataset:
    """Assemble redacted full-replay training data + synthetic rare-class anchors.

    Enforces ``assert_no_frozen_leakage`` across ALL examples before writing the
    combined dataset JSONL.
    """
    frozen_index = build_frozen_index(
        public_dir=public_frozen_dir,
        private_dir=private_frozen_dir,
        config=config,
    )

    replay_examples: list[TrainingExample] = []
    if dataset_paths:
        loaded = load_training_examples(dataset_paths)
        for _path, batch in loaded:
            for ex in batch:
                redacted_req = redact_request(ex.request, config)
                redacted_quote = (
                    redact_payload(ex.expected_quote, config, repo=redacted_req.repo)
                    if ex.expected_quote is not None
                    else None
                )
                replay_examples.append(
                    ex.model_copy(
                        update={"request": redacted_req, "expected_quote": redacted_quote}
                    )
                )
    else:
        raw_entries = (
            list(replay_entries)
            if replay_entries is not None
            else load_replay_buffer(
                replay_path if replay_path is not None else replay_buffer_path(config)
            )
        )
        trainable = select_training_split(
            raw_entries,
            config=config,
            public_frozen_dir=public_frozen_dir,
            private_frozen_dir=private_frozen_dir,
            balance_good_merges=True,
            seed=seed,
        )
        replay_examples = [_replay_entry_to_training_example(e, config) for e in trainable]

    resolved_anchors = (
        config.training.rare_class_anchors_per_reason
        if anchors_per_reason is None
        else anchors_per_reason
    )
    anchors = generate_rare_class_anchors(per_reason=resolved_anchors, seed=seed)

    combined = [*replay_examples, *anchors]
    if not combined:
        raise ValueError(
            "Full-replay dataset is empty (no trainable Replay Buffer entries or anchors)"
        )

    # Hard frozen-suite leakage guard BEFORE any VM is booted or data uploaded
    assert_no_frozen_leakage(
        [ex.model_dump(mode="json") for ex in combined],
        frozen_index=frozen_index,
    )

    resolved_out = Path(output_path).expanduser().resolve()
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved_out.with_name(f".{resolved_out.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for ex in combined:
            fh.write(ex.model_dump_json() + "\n")
    os.replace(tmp, resolved_out)

    by_reason: dict[str, int] = {}
    for ex in combined:
        if ex.expected_reason is not None:
            key = ex.expected_reason.value
            by_reason[key] = by_reason.get(key, 0) + 1

    return PreparedReplayDataset(
        dataset_path=str(resolved_out),
        replay_examples_count=len(replay_examples),
        synthetic_anchor_count=len(anchors),
        total_examples_count=len(combined),
        contains_private_data=any(ex.is_private for ex in combined),
        by_reason=by_reason,
    )


# ---------------------------------------------------------------------------
# Ephemeral lifecycle orchestrator with unconditional `try ... finally` termination
# ---------------------------------------------------------------------------


def _write_audit_log(
    audit_path: Path,
    *,
    spec: CloudJobSpec,
    vm: VMInstance | None,
    events: Sequence[LifecycleEvent],
    outcome: str,
    vm_terminated: bool,
    termination_attempts: int,
    error: str | None = None,
) -> Path:
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "run_id": spec.run_id,
        "provider": spec.provider,
        "instance_type": spec.instance_type,
        "spot": spec.spot,
        "base_model_hf": spec.base_model_hf,
        "artifact_bucket": spec.artifact_bucket,
        "instance_id": vm.instance_id if vm is not None else None,
        "outcome": outcome,
        "vm_terminated": vm_terminated,
        "termination_attempts": termination_attempts,
        "error": error,
        "events": [ev.model_dump(mode="json") for ev in events],
    }
    tmp = audit_path.with_name(f".{audit_path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, audit_path)
    return audit_path


def _resolve_exported_artifacts(
    run_dir: Path,
) -> tuple[Path, TrainingManifest, Path, Path, Path, Path, Path]:
    manifest_path = run_dir / "training-manifest.json"
    if not manifest_path.is_file():
        raise CloudRunnerError(
            f"Exported artifact bundle missing training-manifest.json in {run_dir}"
        )
    manifest = load_training_manifest(manifest_path)

    adapter_dir = run_dir / "adapter"
    gguf_dir = run_dir / "gguf"
    modelfile = gguf_dir / "Modelfile"
    if not modelfile.is_file():
        raise CloudRunnerError(f"Exported artifact bundle missing Modelfile at {modelfile}")

    q4_matches = sorted(gguf_dir.glob("*Q4_K_M*.gguf"))
    q8_matches = sorted(gguf_dir.glob("*Q8_0*.gguf"))
    q4_path = q4_matches[0] if q4_matches else Path(manifest.artifacts.gguf_q4_k_m or "")
    q8_path = q8_matches[0] if q8_matches else Path(manifest.artifacts.gguf_q8_0 or "")

    if not q4_path.is_file():
        raise CloudRunnerError(f"Exported artifact bundle missing Q4_K_M GGUF in {gguf_dir}")
    if not q8_path.is_file():
        raise CloudRunnerError(f"Exported artifact bundle missing Q8_0 GGUF in {gguf_dir}")

    return manifest_path, manifest, adapter_dir, gguf_dir, q4_path, q8_path, modelfile


def run_cloud_lora_job(
    config: OliveOilConfig,
    options: CloudRunOptions,
    *,
    replay_entries: Sequence[ReplayBufferEntry] | None = None,
    provider: CloudProvider | None = None,
    executor: CommandExecutor | None = None,
    backend_runner: BackendRunner | None = None,
) -> CloudRunResult:
    """Run an ephemeral cloud GPU full-replay LoRA job with unconditional VM termination."""
    # Step 0a: Clean base-weight guard BEFORE booting any VM (never incremental LoRA-on-LoRA)
    resolved_base_model = validate_base_model_source(
        options.base_model_hf or config.training.base_model_hf,
        resume_from_adapter=options.resume_from_adapter,
    )

    resolved_provider_name: ProviderName = (
        options.provider if options.provider is not None else config.training.provider
    )
    resolved_instance_type = (
        options.instance_type
        if options.instance_type is not None
        else config.training.instance_type
    )
    resolved_spot = options.spot if options.spot is not None else config.training.spot
    resolved_bucket = (
        options.artifact_bucket
        if options.artifact_bucket is not None
        else config.training.artifact_bucket
    )
    resolved_timeout = (
        options.timeout_secs
        if options.timeout_secs is not None
        else config.training.job_timeout_secs
    )
    resolved_term_retries = (
        options.termination_retries
        if options.termination_retries is not None
        else config.training.termination_retries
    )

    now = datetime.now(UTC)
    run_id = options.run_id or (
        f"lora-{now.strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"
    )
    run_dir = (
        Path(options.output_dir).expanduser().resolve()
        if options.output_dir is not None
        else (Path(config.storage.data_dir).expanduser() / "runs" / run_id).resolve()
    )
    dataset_out = run_dir / "full_replay_dataset.jsonl"

    active_provider = provider or build_cloud_provider(
        resolved_provider_name,
        config=config,
        executor=executor,
        backend_runner=backend_runner,
        export_script=options.export_script,
    )

    spec = CloudJobSpec(
        run_id=run_id,
        provider=active_provider.provider_name,
        instance_type=resolved_instance_type,
        spot=resolved_spot,
        artifact_bucket=resolved_bucket,
        base_model_hf=resolved_base_model,
        dataset_path=dataset_out,
        run_dir=run_dir,
        timeout_secs=resolved_timeout,
        backend=options.backend,
        export_dry_run=options.export_dry_run,
        epochs=options.epochs,
        seed=options.seed,
        num_ctx=config.inference.num_ctx,
        temperature=config.inference.temperature,
        region=config.training.region,
        zone=config.training.zone,
        project=config.training.project,
        resource_group=config.training.resource_group,
        image=config.training.image,
        subnet_id=config.training.subnet_id,
        key_name=config.training.key_name,
        ssh_user=config.training.ssh_user,
        public_frozen_dir=options.public_frozen_dir,
        private_frozen_dir=options.private_frozen_dir,
    )

    # Step 0b: Validate provider config BEFORE booting VM or writing run artifacts
    active_provider.validate_config(spec)

    # Step 0c: Prepare redacted Replay Buffer + synthetic rare-class anchors + leakage guard
    # BEFORE booting any VM (so leaked data never reaches a cloud VM or incurs GPU cost).
    prepared = prepare_full_replay_dataset(
        config,
        output_path=dataset_out,
        replay_entries=replay_entries,
        replay_path=options.replay_buffer_path,
        dataset_paths=options.dataset_paths,
        anchors_per_reason=options.anchors_per_reason,
        public_frozen_dir=options.public_frozen_dir,
        private_frozen_dir=options.private_frozen_dir,
        seed=options.seed,
    )

    events: list[LifecycleEvent] = []

    def _record(
        phase: str,
        status: Literal["started", "succeeded", "failed", "retrying"],
        *,
        instance_id: str | None = None,
        attempt: int = 1,
        detail: str = "",
    ) -> None:
        events.append(
            LifecycleEvent(
                ts=datetime.now(UTC).isoformat(),
                phase=phase,
                status=status,
                instance_id=instance_id,
                attempt=attempt,
                detail=detail,
            )
        )

    audit_path = run_dir / "cloud-run-audit.json"
    vm: VMInstance | None = None
    vm_terminated = False
    termination_attempts = 0
    artifact_uri = ""
    primary_exc: BaseException | None = None
    term_exc: BaseException | None = None

    _record("boot_vm", "started", detail=f"{spec.provider}:{spec.instance_type} spot={spec.spot}")
    vm = active_provider.boot_vm(spec)
    _record(
        "boot_vm",
        "succeeded",
        instance_id=vm.instance_id,
        detail=f"booted {vm.instance_id} ({vm.instance_type})",
    )

    try:
        _record("upload_inputs", "started", instance_id=vm.instance_id)
        remote_dataset = active_provider.upload_inputs(vm, spec)
        _record(
            "upload_inputs",
            "succeeded",
            instance_id=vm.instance_id,
            detail=remote_dataset,
        )

        _record("run_training", "started", instance_id=vm.instance_id)
        active_provider.run_training(vm, spec, remote_dataset)
        _record("run_training", "succeeded", instance_id=vm.instance_id)

        _record("run_export", "started", instance_id=vm.instance_id)
        active_provider.run_export(vm, spec)
        _record("run_export", "succeeded", instance_id=vm.instance_id)

        _record("upload_artifacts", "started", instance_id=vm.instance_id)
        artifact_uri = active_provider.upload_artifacts(vm, spec)
        _record(
            "upload_artifacts",
            "succeeded",
            instance_id=vm.instance_id,
            detail=artifact_uri,
        )
    except BaseException as exc:
        primary_exc = exc
        _record(
            "job_execution",
            "failed",
            instance_id=vm.instance_id,
            detail=f"{type(exc).__name__}: {exc}",
        )
        raise
    finally:
        # UNCONDITIONAL VM TERMINATION with retries and audit logging
        max_attempts = max(1, resolved_term_retries)
        for attempt in range(1, max_attempts + 1):
            termination_attempts = attempt
            _record(
                "terminate_vm",
                "started" if attempt == 1 else "retrying",
                instance_id=vm.instance_id,
                attempt=attempt,
            )
            try:
                active_provider.terminate_vm(vm, spec)
                vm_terminated = True
                _record(
                    "terminate_vm",
                    "succeeded",
                    instance_id=vm.instance_id,
                    attempt=attempt,
                    detail=f"terminated {vm.instance_id}",
                )
                break
            except BaseException as exc:
                term_exc = exc
                _record(
                    "terminate_vm",
                    "failed",
                    instance_id=vm.instance_id,
                    attempt=attempt,
                    detail=f"{type(exc).__name__}: {exc}",
                )
                if attempt < max_attempts and options.termination_retry_delay_secs > 0:
                    time.sleep(options.termination_retry_delay_secs)

        _write_audit_log(
            audit_path,
            spec=spec,
            vm=vm,
            events=events,
            outcome="succeeded" if primary_exc is None and vm_terminated else "failed",
            vm_terminated=vm_terminated,
            termination_attempts=termination_attempts,
            error=(
                f"{type(primary_exc).__name__}: {primary_exc}"
                if primary_exc is not None
                else (f"{type(term_exc).__name__}: {term_exc}" if term_exc is not None else None)
            ),
        )
        if isinstance(primary_exc, CloudRunnerError) and primary_exc.audit_log_path is None:
            primary_exc.audit_log_path = str(audit_path)

        if not vm_terminated:
            msg = (
                f"Failed to terminate ephemeral VM '{vm.instance_id}' after "
                f"{termination_attempts} attempt(s): {term_exc}"
            )
            if primary_exc is not None:
                msg = f"{msg} (while handling {type(primary_exc).__name__}: {primary_exc})"
            raise CloudTerminationError(msg, audit_log_path=str(audit_path)) from (
                primary_exc or term_exc
            )

    (
        manifest_path,
        _manifest,
        adapter_dir,
        gguf_dir,
        q4_path,
        q8_path,
        modelfile,
    ) = _resolve_exported_artifacts(run_dir)

    return CloudRunResult(
        run_id=run_id,
        provider=active_provider.provider_name,
        instance_type=spec.instance_type,
        spot=spec.spot,
        instance_id=vm.instance_id,
        base_model_hf=spec.base_model_hf,
        artifact_bucket=spec.artifact_bucket,
        artifact_uri=artifact_uri,
        run_dir=str(run_dir),
        dataset_path=prepared.dataset_path,
        replay_examples_count=prepared.replay_examples_count,
        synthetic_anchor_count=prepared.synthetic_anchor_count,
        manifest_path=str(manifest_path),
        adapter_dir=str(adapter_dir),
        gguf_dir=str(gguf_dir),
        gguf_q4_k_m=str(q4_path),
        gguf_q8_0=str(q8_path),
        modelfile=str(modelfile),
        vm_terminated=vm_terminated,
        termination_attempts=termination_attempts,
        audit_log_path=str(audit_path),
        lifecycle_events=events,
    )


def format_cloud_run_result(result: CloudRunResult) -> str:
    """Format a `CloudRunResult` as concise human-readable text."""
    return (
        f"Olive Oil cloud LoRA run complete: {result.run_id}\n"
        f"- provider:          {result.provider} ({result.instance_type}, spot={result.spot})\n"
        f"- instance_id:       {result.instance_id} "
        f"(terminated={result.vm_terminated}, attempts={result.termination_attempts})\n"
        f"- base_model_hf:     {result.base_model_hf}\n"
        f"- dataset_samples:   replay={result.replay_examples_count}, "
        f"rare_anchors={result.synthetic_anchor_count}\n"
        f"- artifact_uri:      {result.artifact_uri}\n"
        f"- manifest_path:     {result.manifest_path}\n"
        f"- gguf_q4_k_m:       {result.gguf_q4_k_m}\n"
        f"- gguf_q8_0:         {result.gguf_q8_0}\n"
        f"- modelfile:         {result.modelfile}\n"
        f"- audit_log_path:    {result.audit_log_path}\n"
    )
