"""Environment diagnostics for `olive-oil doctor`."""

from __future__ import annotations

import os
import shutil
import tomllib
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from olive_oil.config import OliveOilConfig, load_config

__all__ = [
    "MIN_DATA_DIR_FREE_GIB",
    "DoctorCheck",
    "DoctorReport",
    "format_doctor_report",
    "run_doctor",
]

MIN_DATA_DIR_FREE_GIB = 20.0
_GIB = 1024**3


class DoctorCheck(BaseModel):
    """Single diagnostic check result emitted by `olive-oil doctor`."""

    model_config = ConfigDict(extra="forbid")

    name: str
    status: Literal["pass", "warn", "fail"]
    required: bool = True
    message: str
    hint: str = ""
    details: dict[str, Any] = Field(default_factory=dict)


class DoctorReport(BaseModel):
    """Structured report for `olive-oil doctor`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    ok: bool
    checks: list[DoctorCheck] = Field(default_factory=list)


def _resolve_existing_ancestor(path: Path) -> Path:
    current = path.expanduser()
    if not current.is_absolute():
        current = Path.cwd() / current
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _model_is_installed(configured_model: str, installed_names: list[str]) -> bool:
    if configured_model in installed_names:
        return True
    return ":" not in configured_model and f"{configured_model}:latest" in installed_names


def _check_inference_backend(
    config: OliveOilConfig,
    *,
    http_client: httpx.Client | None = None,
) -> tuple[DoctorCheck, DoctorCheck | None]:
    base_url = config.inference.base_url.rstrip("/")
    timeout = min(float(config.inference.timeout_secs), 5.0)

    def _get(url: str, headers: dict[str, str] | None = None) -> httpx.Response:
        if http_client is not None:
            return http_client.get(url, headers=headers, timeout=timeout)
        with httpx.Client(timeout=timeout) as client:
            return client.get(url, headers=headers)

    if config.inference.backend == "ollama":
        tags_url = f"{base_url}/api/tags"
        try:
            resp = _get(tags_url)
            resp.raise_for_status()
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            return (
                DoctorCheck(
                    name="ollama",
                    status="fail",
                    required=True,
                    message=f"Ollama is unreachable at {tags_url}: {exc}",
                    hint=(
                        f"Start Ollama and ensure it is listening on {base_url} "
                        "(or update inference.base_url in olive-oil.toml)."
                    ),
                    details={"base_url": base_url},
                ),
                None,
            )

        raw_models = payload.get("models") if isinstance(payload, dict) else None
        model_names = [
            str(entry["name"])
            for entry in (raw_models if isinstance(raw_models, list) else [])
            if isinstance(entry, dict) and "name" in entry
        ]
        reach_check = DoctorCheck(
            name="ollama",
            status="pass",
            required=True,
            message=f"Ollama reachable at {base_url} ({len(model_names)} model(s) installed)",
            details={"base_url": base_url, "installed_models": model_names},
        )
        configured = config.inference.model
        if _model_is_installed(configured, model_names):
            model_check = DoctorCheck(
                name="configured_model",
                status="pass",
                required=False,
                message=f"Configured model '{configured}' is installed in Ollama",
                details={"model": configured},
            )
        else:
            model_check = DoctorCheck(
                name="configured_model",
                status="warn",
                required=False,
                message=f"Configured model '{configured}' is not yet pulled in Ollama",
                hint=(
                    f"Run `ollama pull {configured}` or select an installed model "
                    "in olive-oil.toml."
                ),
                details={"model": configured, "installed_models": model_names},
            )
        return reach_check, model_check

    # OpenAI-compatible backend
    models_url = f"{base_url}/models" if base_url.endswith("/v1") else f"{base_url}/v1/models"
    headers = (
        {"Authorization": f"Bearer {config.inference.api_key}"}
        if config.inference.api_key
        else None
    )
    try:
        resp = _get(models_url, headers=headers)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        return (
            DoctorCheck(
                name="ollama",
                status="fail",
                required=True,
                message=f"OpenAI-compatible backend unreachable at {models_url}: {exc}",
                hint=f"Check inference.base_url ({base_url}) and inference.api_key.",
                details={"base_url": base_url, "backend": config.inference.backend},
            ),
            None,
        )

    return (
        DoctorCheck(
            name="ollama",
            status="pass",
            required=True,
            message=f"OpenAI-compatible backend reachable at {base_url}",
            details={"base_url": base_url, "backend": config.inference.backend},
        ),
        None,
    )


def _check_disk_space(
    config: OliveOilConfig,
    *,
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> DoctorCheck:
    target = Path(config.storage.data_dir).expanduser()
    probe_path = _resolve_existing_ancestor(target)
    usage_fn = shutil.disk_usage if disk_usage_fn is None else disk_usage_fn

    try:
        usage = usage_fn(probe_path)
    except OSError as exc:
        return DoctorCheck(
            name="disk_space",
            status="fail",
            required=True,
            message=f"Unable to inspect disk space for data_dir '{target}': {exc}",
            hint="Ensure storage.data_dir points to an accessible mounted filesystem.",
            details={"data_dir": str(target), "probe_path": str(probe_path)},
        )

    free_gib = usage.free / _GIB
    if free_gib >= MIN_DATA_DIR_FREE_GIB:
        return DoctorCheck(
            name="disk_space",
            status="pass",
            required=True,
            message=(
                f"data_dir '{target}' has {free_gib:.1f} GiB free "
                f"(>= {MIN_DATA_DIR_FREE_GIB:.0f} GiB required)"
            ),
            details={
                "data_dir": str(target),
                "probe_path": str(probe_path),
                "free_gib": round(free_gib, 2),
                "required_gib": MIN_DATA_DIR_FREE_GIB,
            },
        )

    return DoctorCheck(
        name="disk_space",
        status="fail",
        required=True,
        message=(
            f"data_dir '{target}' has only {free_gib:.1f} GiB free "
            f"(< {MIN_DATA_DIR_FREE_GIB:.0f} GiB required)"
        ),
        hint=(
            "Set [storage].data_dir in olive-oil.toml or OLIVE_OIL_DATA_DIR to a volume "
            f"with at least {MIN_DATA_DIR_FREE_GIB:.0f} GiB free."
        ),
        details={
            "data_dir": str(target),
            "probe_path": str(probe_path),
            "free_gib": round(free_gib, 2),
            "required_gib": MIN_DATA_DIR_FREE_GIB,
        },
    )


def _check_cloud_credentials(
    config: OliveOilConfig,
    env: Mapping[str, str],
) -> DoctorCheck:
    provider = config.training.provider
    home = Path(env["HOME"]) if env.get("HOME") else Path.home()
    hf_present = bool(env.get("HF_TOKEN", "").strip())

    if provider == "local":
        return DoctorCheck(
            name="cloud_credentials",
            status="pass",
            required=False,
            message="Training provider is 'local' (cloud credentials not required)",
            details={"provider": provider, "hf_token_set": hf_present},
        )

    if provider == "aws":
        has_env = bool(
            (env.get("AWS_ACCESS_KEY_ID") and env.get("AWS_SECRET_ACCESS_KEY"))
            or env.get("AWS_PROFILE")
            or env.get("AWS_WEB_IDENTITY_TOKEN_FILE")
        )
        aws_creds = home / ".aws" / "credentials"
        aws_cfg = home / ".aws" / "config"
        has_file = aws_creds.is_file() or aws_cfg.is_file()
        if has_env or has_file:
            cred_file = aws_creds if aws_creds.is_file() else aws_cfg
            source = "environment" if has_env else str(cred_file)
            return DoctorCheck(
                name="cloud_credentials",
                status="pass",
                required=False,
                message=f"AWS credentials detected ({source})",
                details={"provider": provider, "source": source, "hf_token_set": hf_present},
            )
        return DoctorCheck(
            name="cloud_credentials",
            status="warn",
            required=False,
            message="Optional AWS credentials not configured (only needed for cloud LoRA runs)",
            hint=(
                "Export AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY (or configure ~/.aws/credentials "
                "/ AWS_PROFILE) before running cloud LoRA training."
            ),
            details={"provider": provider, "hf_token_set": hf_present},
        )

    if provider == "gcp":
        gac = env.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        adc = home / ".config" / "gcloud" / "application_default_credentials.json"
        if (gac and Path(gac).is_file()) or adc.is_file():
            source = gac if (gac and Path(gac).is_file()) else str(adc)
            return DoctorCheck(
                name="cloud_credentials",
                status="pass",
                required=False,
                message=f"GCP credentials detected ({source})",
                details={"provider": provider, "source": source, "hf_token_set": hf_present},
            )
        return DoctorCheck(
            name="cloud_credentials",
            status="warn",
            required=False,
            message="Optional GCP credentials not configured (only needed for cloud LoRA runs)",
            hint=(
                "Set GOOGLE_APPLICATION_CREDENTIALS to a service account JSON or run "
                "`gcloud auth application-default login` before cloud LoRA training."
            ),
            details={"provider": provider, "hf_token_set": hf_present},
        )

    # provider == "azure"
    has_env = bool(
        (
            env.get("AZURE_CLIENT_ID")
            and env.get("AZURE_TENANT_ID")
            and env.get("AZURE_CLIENT_SECRET")
        )
        or env.get("AZURE_SUBSCRIPTION_ID")
    )
    azure_profile = home / ".azure" / "azureProfile.json"
    if has_env or azure_profile.is_file():
        source = "environment" if has_env else str(azure_profile)
        return DoctorCheck(
            name="cloud_credentials",
            status="pass",
            required=False,
            message=f"Azure credentials detected ({source})",
            details={"provider": provider, "source": source, "hf_token_set": hf_present},
        )
    return DoctorCheck(
        name="cloud_credentials",
        status="warn",
        required=False,
        message="Optional Azure credentials not configured (only needed for cloud LoRA runs)",
        hint=(
            "Set AZURE_CLIENT_ID, AZURE_TENANT_ID, AZURE_CLIENT_SECRET (or run `az login`) "
            "before cloud LoRA training."
        ),
        details={"provider": provider, "hf_token_set": hf_present},
    )


def run_doctor(
    *,
    config_path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    http_client: httpx.Client | None = None,
    disk_usage_fn: Callable[[Path], Any] | None = None,
) -> DoctorReport:
    """Run all Olive Oil environment diagnostics and return a structured report."""
    active_env = os.environ if env is None else env
    checks: list[DoctorCheck] = []

    try:
        config = load_config(config_path, env=active_env)
    except (FileNotFoundError, ValidationError, tomllib.TOMLDecodeError, ValueError) as exc:
        checks.append(
            DoctorCheck(
                name="config",
                status="fail",
                required=True,
                message=f"Configuration is invalid or unreadable: {exc}",
                hint=(
                    "Fix TOML syntax / schema errors in olive-oil.toml or copy "
                    "olive-oil.example.toml to ~/.config/olive-oil/olive-oil.toml."
                ),
            )
        )
        return DoctorReport(ok=False, checks=checks)

    rubric_file = config.normalizer.custom_rubric_file.strip()
    if rubric_file and not Path(rubric_file).expanduser().is_file():
        checks.append(
            DoctorCheck(
                name="config",
                status="fail",
                required=True,
                message=f"Configured normalizer.custom_rubric_file not found: {rubric_file}",
                hint=(
                    "Create the rubric file or clear normalizer.custom_rubric_file "
                    "in olive-oil.toml."
                ),
            )
        )
    else:
        checks.append(
            DoctorCheck(
                name="config",
                status="pass",
                required=True,
                message="Configuration parsed and validated successfully",
                details={
                    "backend": config.inference.backend,
                    "model": config.inference.model,
                    "data_dir": config.storage.data_dir,
                },
            )
        )

    reach_check, model_check = _check_inference_backend(config, http_client=http_client)
    checks.append(reach_check)
    if model_check is not None:
        checks.append(model_check)

    checks.append(_check_disk_space(config, disk_usage_fn=disk_usage_fn))
    checks.append(_check_cloud_credentials(config, active_env))

    ok = all(c.status != "fail" for c in checks if c.required)
    return DoctorReport(ok=ok, checks=checks)


def format_doctor_report(report: DoctorReport) -> str:
    """Format a ``DoctorReport`` into clear human-readable pass/warn/fail lines."""
    lines: list[str] = ["Olive Oil Doctor", ""]
    for check in report.checks:
        tag = check.status.upper()
        lines.append(f"[{tag}] {check.name}: {check.message}")
        if check.hint:
            lines.append(f"       hint: {check.hint}")
    lines.append("")
    summary = (
        "OK (all required checks passed)"
        if report.ok
        else "FAILED (fix required checks above)"
    )
    lines.append(f"Overall: {summary}")
    return "\n".join(lines) + "\n"
