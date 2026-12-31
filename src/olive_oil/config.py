"""TOML configuration loader, environment-variable overrides, and per-repo resolution."""

from __future__ import annotations

import copy
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DAY1_CANDIDATE_MODELS: tuple[str, ...] = (
    "atla/selene-mini",
    "Flow-Judge-v0.1",
    "ibm/granite3.3-guardian:8b",
    "qwen3.5:4b",
    "qwen2.5-coder:3b-instruct-q8_0",
)


class StorageConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_dir: str = "./olive-oil-data"
    hf_cache_dir: str = "./olive-oil-data/hf-cache"


class ServerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = "127.0.0.1"
    port: int = Field(default=8787, ge=1, le=65535)


class InferenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend: Literal["ollama", "openai-compatible"] = "ollama"
    base_url: str = "http://127.0.0.1:11434"
    model: str = "atla/selene-mini"
    shadow_model: str = ""
    timeout_secs: float = Field(default=30.0, gt=0.0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    num_ctx: int = Field(default=4096, ge=256)
    api_key: str = ""


class SectionBudgetsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request: int = Field(default=400, ge=0)
    signal_hits: int = Field(default=300, ge=0)
    sensitive_and_review: int = Field(default=650, ge=0)
    choices_and_verify: int = Field(default=300, ge=0)
    diff: int = Field(default=850, ge=0)


class NormalizerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_input_tokens: int = Field(default=2500, ge=1)
    hard_token_ceiling: int = Field(default=3072, ge=1)
    section_order: list[str] = Field(
        default_factory=lambda: [
            "request",
            "signal_hits",
            "sensitive_and_review",
            "choices_and_verify",
            "diff",
        ]
    )
    section_budgets: SectionBudgetsConfig = Field(default_factory=SectionBudgetsConfig)
    custom_rubric_file: str = ""


class VerifierConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_quote_chars: int = Field(default=8, ge=1)
    max_repair_retries: int = Field(default=1, ge=0)
    allow_cross_source_rescue: bool = True
    fail_open_on_unusable: bool = True


class CredentialPathsSignalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    exclude_paths: list[str] = Field(
        default_factory=lambda: ["tests/fixtures/**", "docs/examples/**"]
    )
    exclude_refs: list[str] = Field(default_factory=list)
    extra_refs: list[str] = Field(default_factory=list)


class SecretValuesSignalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    exclude_patterns: list[str] = Field(
        default_factory=lambda: ["sk_test_fake", "EXAMPLE", "netlify.*qr"]
    )


class SignalsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    credential_paths: CredentialPathsSignalConfig = Field(
        default_factory=CredentialPathsSignalConfig
    )
    secret_values: SecretValuesSignalConfig = Field(default_factory=SecretValuesSignalConfig)


class FewShotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    embedding_model: str = "qwen3-embedding:0.6b"
    top_k: int = Field(default=3, ge=0, le=20)
    max_tokens: int = Field(default=350, ge=0)
    min_similarity: float = Field(default=0.1, ge=-1.0, le=1.0)
    bank_path: str = ""
    prompt_bundle_path: str = ""


class SetFitConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    model_path: str = ""
    embedding_model: str = "qwen3-embedding:0.6b"
    sentence_transformer_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    borderline_low: float = Field(default=0.35, ge=0.0, le=1.0)
    borderline_high: float = Field(default=0.65, ge=0.0, le=1.0)
    calibration_weight: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_borderline_band(self) -> SetFitConfig:
        if self.borderline_low > self.borderline_high:
            raise ValueError(
                f"setfit.borderline_low ({self.borderline_low}) must be <= "
                f"setfit.borderline_high ({self.borderline_high})"
            )
        return self


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: Literal["aws", "gcp", "azure", "local"] = "aws"
    instance_type: str = "g6.xlarge"
    spot: bool = True
    artifact_bucket: str = ""
    base_model_hf: str = "AtlaAI/Selene-1-Mini-Llama-3.1-8B"
    min_real_samples_for_lora: int = Field(default=200, ge=1)
    hf_repo: str = ""
    hf_private: bool = True
    region: str = ""
    zone: str = ""
    project: str = ""
    resource_group: str = ""
    image: str = ""
    subnet_id: str = ""
    key_name: str = ""
    ssh_user: str = ""
    job_timeout_secs: int = Field(default=7200, ge=1)
    termination_retries: int = Field(default=3, ge=1)
    rare_class_anchors_per_reason: int = Field(default=4, ge=0)


class EarlyExitConfig(BaseModel):
    """Optional CPU early-exit cascade router configuration (disabled by default)."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    max_hold_probability: float = Field(default=0.02, ge=0.0, le=1.0)
    model_path: str = ""


class BenchmarkConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidates: list[str] = Field(default_factory=lambda: list(DAY1_CANDIDATE_MODELS))


class OliveOilConfig(BaseModel):
    """Top-level configuration model loaded from TOML + env overrides."""

    model_config = ConfigDict(extra="forbid")

    storage: StorageConfig = Field(default_factory=StorageConfig)
    server: ServerConfig = Field(default_factory=ServerConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    normalizer: NormalizerConfig = Field(default_factory=NormalizerConfig)
    verifier: VerifierConfig = Field(default_factory=VerifierConfig)
    signals: SignalsConfig = Field(default_factory=SignalsConfig)
    fewshot: FewShotConfig = Field(default_factory=FewShotConfig)
    setfit: SetFitConfig = Field(default_factory=SetFitConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    early_exit: EarlyExitConfig = Field(default_factory=EarlyExitConfig)
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    repos: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def for_repo(self, repo: str | None) -> OliveOilConfig:
        """Return a copy of this configuration with per-repo overrides deep-merged."""
        if not repo or repo not in self.repos:
            return self.model_copy(deep=True)
        base_data = self.model_dump()
        override = copy.deepcopy(self.repos[repo])
        override.pop("repos", None)
        merged = _deep_merge(base_data, override)
        return OliveOilConfig.model_validate(merged)


_ENV_ALIASES: dict[str, tuple[str, ...]] = {
    "OLIVE_OIL_DATA_DIR": ("storage", "data_dir"),
    "OLIVE_OIL_HF_CACHE_DIR": ("storage", "hf_cache_dir"),
    "OLIVE_OIL_SERVER_HOST": ("server", "host"),
    "OLIVE_OIL_SERVER_PORT": ("server", "port"),
    "OLIVE_OIL_INFERENCE_BACKEND": ("inference", "backend"),
    "OLIVE_OIL_INFERENCE_BASE_URL": ("inference", "base_url"),
    "OLIVE_OIL_INFERENCE_MODEL": ("inference", "model"),
    "OLIVE_OIL_INFERENCE_SHADOW_MODEL": ("inference", "shadow_model"),
    "OLIVE_OIL_INFERENCE_TIMEOUT_SECS": ("inference", "timeout_secs"),
    "OLIVE_OIL_INFERENCE_TEMPERATURE": ("inference", "temperature"),
    "OLIVE_OIL_INFERENCE_NUM_CTX": ("inference", "num_ctx"),
    "OLIVE_OIL_INFERENCE_API_KEY": ("inference", "api_key"),
    "OLIVE_OIL_FAIL_OPEN": ("verifier", "fail_open_on_unusable"),
    "OLIVE_OIL_FEWSHOT_EMBEDDING_MODEL": ("fewshot", "embedding_model"),
    "OLIVE_OIL_FEWSHOT_BANK_PATH": ("fewshot", "bank_path"),
    "OLIVE_OIL_FEWSHOT_PROMPT_BUNDLE_PATH": ("fewshot", "prompt_bundle_path"),
    "OLIVE_OIL_SETFIT_ENABLED": ("setfit", "enabled"),
    "OLIVE_OIL_SETFIT_MODEL_PATH": ("setfit", "model_path"),
    "OLIVE_OIL_SETFIT_EMBEDDING_MODEL": ("setfit", "embedding_model"),
    "OLIVE_OIL_TRAINING_PROVIDER": ("training", "provider"),
    "OLIVE_OIL_TRAINING_INSTANCE_TYPE": ("training", "instance_type"),
    "OLIVE_OIL_TRAINING_SPOT": ("training", "spot"),
    "OLIVE_OIL_TRAINING_ARTIFACT_BUCKET": ("training", "artifact_bucket"),
    "OLIVE_OIL_TRAINING_BASE_MODEL_HF": ("training", "base_model_hf"),
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _set_nested(data: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    cursor = data
    for key in path[:-1]:
        existing = cursor.get(key)
        if not isinstance(existing, dict):
            existing = {}
            cursor[key] = existing
        cursor = existing
    cursor[path[-1]] = value


def _default_config_path(env: Mapping[str, str]) -> Path:
    xdg = env.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "olive-oil" / "olive-oil.toml"
    home = env.get("HOME")
    base = Path(home) if home else Path.home()
    return base / ".config" / "olive-oil" / "olive-oil.toml"


def _apply_env_overrides(data: dict[str, Any], env: Mapping[str, str]) -> dict[str, Any]:
    updated = copy.deepcopy(data)

    for env_key, nested_path in _ENV_ALIASES.items():
        if env_key in env and env[env_key] != "":
            _set_nested(updated, nested_path, env[env_key])

    prefix = "OLIVE_OIL__"
    for env_key, raw_value in env.items():
        if not env_key.startswith(prefix) or raw_value == "":
            continue
        parts = tuple(part.lower() for part in env_key[len(prefix) :].split("__") if part)
        if len(parts) >= 2:
            _set_nested(updated, parts, raw_value)

    return updated


def load_config(
    config_path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> OliveOilConfig:
    """Load Olive Oil configuration from TOML file and environment-variable overrides.

    Resolution order for the TOML file:
    1. Explicit ``config_path`` (must exist)
    2. ``OLIVE_OIL_CONFIG`` environment variable (must exist if set)
    3. ``$XDG_CONFIG_HOME/olive-oil/olive-oil.toml`` or ``~/.config/olive-oil/olive-oil.toml``
       (optional; falls back to defaults if absent)
    """
    active_env = os.environ if env is None else env
    raw_data: dict[str, Any] = {}

    resolved_path: Path | None = None
    must_exist = False
    if config_path is not None:
        resolved_path = Path(config_path)
        must_exist = True
    elif active_env.get("OLIVE_OIL_CONFIG"):
        resolved_path = Path(active_env["OLIVE_OIL_CONFIG"])
        must_exist = True
    else:
        candidate = _default_config_path(active_env)
        if candidate.is_file():
            resolved_path = candidate

    if resolved_path is not None:
        if not resolved_path.is_file():
            if must_exist:
                raise FileNotFoundError(f"Olive Oil config file not found: {resolved_path}")
        else:
            with resolved_path.open("rb") as fh:
                raw_data = tomllib.load(fh)

    merged_data = _apply_env_overrides(raw_data, active_env)
    return OliveOilConfig.model_validate(merged_data)
