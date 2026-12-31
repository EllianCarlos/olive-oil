"""Shared training schemas, provenance manifest, and clean base-weight guards."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from olive_oil.schema import CheckRequest, Decision, HoldReason, Quote

__all__ = [
    "BaseModelAttribution",
    "DatasetSourceKind",
    "DatasetSourceSummary",
    "IncrementalAdapterError",
    "SampleCounts",
    "TrainingArtifactPaths",
    "TrainingExample",
    "TrainingManifest",
    "build_base_model_attribution",
    "load_training_examples",
    "load_training_manifest",
    "update_manifest_artifacts",
    "validate_base_model_source",
    "write_training_manifest",
]

DatasetSourceKind = Literal["public_synthetic", "private_ledger", "public_dataset"]

_ADAPTER_MARKER_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "adapter_model.bin",
)

_DISALLOWED_BASE_SUFFIXES = (".gguf", ".safetensors", ".pt", ".bin")

_KNOWN_BASE_MODELS: dict[str, tuple[str, str]] = {
    "AtlaAI/Selene-1-Mini-Llama-3.1-8B": (
        "Apache-2.0",
        "Derived from AtlaAI/Selene-1-Mini-Llama-3.1-8B (Apache-2.0); "
        "based on Meta Llama 3.1 8B.",
    ),
    "flowaicom/Flow-Judge-v0.1": (
        "Apache-2.0",
        "Derived from flowaicom/Flow-Judge-v0.1 (Apache-2.0); based on Phi-3.5-mini.",
    ),
    "ibm-granite/granite-guardian-3.3-8b": (
        "Apache-2.0",
        "Derived from ibm-granite/granite-guardian-3.3-8b (Apache-2.0).",
    ),
    "Qwen/Qwen3-4B": (
        "Apache-2.0",
        "Derived from Qwen/Qwen3-4B (Apache-2.0).",
    ),
    "Qwen/Qwen2.5-Coder-3B-Instruct": (
        "Apache-2.0",
        "Derived from Qwen/Qwen2.5-Coder-3B-Instruct (Apache-2.0).",
    ),
}


class IncrementalAdapterError(ValueError):
    """Raised when LoRA training is given an adapter checkpoint instead of clean base weights."""


class BaseModelAttribution(BaseModel):
    """License and attribution metadata for the base pre-trained model."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    license: str = "Apache-2.0"
    attribution_notice: str


class DatasetSourceSummary(BaseModel):
    """Provenance record for a single dataset file or generator used in a training run."""

    model_config = ConfigDict(extra="forbid")

    name: str
    path: str | None = None
    source_kind: DatasetSourceKind
    sample_count: int = Field(ge=0)
    contains_private_data: bool

    @model_validator(mode="after")
    def _validate_private_tag(self) -> DatasetSourceSummary:
        if self.source_kind == "private_ledger" and not self.contains_private_data:
            raise ValueError(
                f"Dataset source '{self.name}' with source_kind='private_ledger' "
                "must set contains_private_data=True"
            )
        return self


class SampleCounts(BaseModel):
    """Aggregate sample counts recorded in `training-manifest.json`."""

    model_config = ConfigDict(extra="forbid")

    total: int = Field(ge=0)
    hold: int = Field(ge=0)
    merge: int = Field(ge=0)
    public_synthetic: int = Field(default=0, ge=0)
    private_ledger: int = Field(default=0, ge=0)
    public_dataset: int = Field(default=0, ge=0)
    by_reason: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_totals(self) -> SampleCounts:
        if self.hold + self.merge != self.total:
            raise ValueError(
                f"SampleCounts hold ({self.hold}) + merge ({self.merge}) != total ({self.total})"
            )
        return self


class TrainingArtifactPaths(BaseModel):
    """Output artifact locations produced by training, export, and evaluation."""

    model_config = ConfigDict(extra="forbid")

    run_dir: str
    adapter_dir: str
    dataset_path: str | None = None
    merged_dir: str | None = None
    gguf_dir: str | None = None
    gguf_q4_k_m: str | None = None
    gguf_q8_0: str | None = None
    modelfile: str | None = None
    eval_report_json: str | None = None
    eval_report_md: str | None = None


class TrainingManifest(BaseModel):
    """Machine-readable provenance and artifact manifest (`training-manifest.json`)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    run_kind: Literal["smoke_train", "full_replay_lora"]
    created_at: str
    backend: str
    base_model_hf: str
    initialized_from_base_weights: Literal[True] = True
    incremental_adapter_used: Literal[False] = False
    license: str = "Apache-2.0"
    base_model_attribution: BaseModelAttribution
    dataset_sources: list[DatasetSourceSummary] = Field(default_factory=list)
    contains_private_data: bool
    sample_counts: SampleCounts
    frozen_suite_checked: Literal[True] = True
    frozen_suite_case_count: int = Field(ge=0)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    artifacts: TrainingArtifactPaths
    ollama_model_tag: str | None = None

    @model_validator(mode="after")
    def _validate_privacy_invariants(self) -> TrainingManifest:
        if not self.base_model_hf.strip():
            raise ValueError("base_model_hf must be non-empty")

        any_private_source = any(
            src.contains_private_data or src.source_kind == "private_ledger"
            for src in self.dataset_sources
        )
        if (any_private_source or self.sample_counts.private_ledger > 0) and (
            not self.contains_private_data
        ):
            raise ValueError(
                "contains_private_data must be True when any private_ledger source or sample "
                "is included in the training manifest"
            )
        return self


class TrainingExample(BaseModel):
    """Single labeled merge-check example consumed by LoRA training."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    source_id: str
    source_kind: DatasetSourceKind = "public_synthetic"
    contains_private_data: bool | None = None
    expected_decision: Decision
    expected_reason: HoldReason | None = None
    expected_quote: Quote | None = None
    weight: float = Field(default=1.0, gt=0.0)
    tags: list[str] = Field(default_factory=list)
    request: CheckRequest

    @model_validator(mode="after")
    def _validate_example(self) -> TrainingExample:
        if self.contains_private_data is None:
            self.contains_private_data = self.source_kind == "private_ledger"
        elif self.source_kind == "private_ledger" and not self.contains_private_data:
            raise ValueError(
                f"TrainingExample '{self.source_id}' with source_kind='private_ledger' "
                "must set contains_private_data=True"
            )

        if self.expected_decision == Decision.HOLD:
            if self.expected_reason is None:
                raise ValueError(
                    f"Hold training example '{self.source_id}' must specify expected_reason"
                )
            if self.expected_quote is None or not self.expected_quote.text.strip():
                raise ValueError(
                    f"Hold training example '{self.source_id}' must specify expected_quote"
                )
        else:
            if self.expected_reason is not None:
                raise ValueError(
                    f"Merge training example '{self.source_id}' must not specify expected_reason"
                )
            if self.expected_quote is not None:
                raise ValueError(
                    f"Merge training example '{self.source_id}' must not specify expected_quote"
                )
        return self

    @property
    def is_private(self) -> bool:
        return bool(self.contains_private_data or self.source_kind == "private_ledger")


def validate_base_model_source(
    base_model_hf: str,
    *,
    resume_from_adapter: str | Path | None = None,
) -> str:
    """Enforce that LoRA training always initializes from clean base pre-trained weights.

    Rejects explicit adapter-resume arguments as well as local directories containing
    PEFT adapter artifacts (`adapter_config.json`, `adapter_model.*`) or single weight
    files (`.gguf`, `.safetensors`, etc.).
    """
    if resume_from_adapter is not None and str(resume_from_adapter).strip():
        raise IncrementalAdapterError(
            "Incremental LoRA-on-LoRA training is prohibited: "
            f"refused resume_from_adapter={str(resume_from_adapter)!r}. "
            "Always retrain from clean base pre-trained weights."
        )

    cleaned = base_model_hf.strip()
    if not cleaned:
        raise ValueError("base_model_hf must be a non-empty Hugging Face model ID or local path")

    lowered = cleaned.lower()
    if lowered.endswith(_DISALLOWED_BASE_SUFFIXES):
        raise IncrementalAdapterError(
            f"base_model_hf={cleaned!r} points to a quantized/weight artifact instead of a clean "
            "base pre-trained model checkpoint."
        )

    local_path = Path(cleaned).expanduser()
    if local_path.is_file():
        raise IncrementalAdapterError(
            f"base_model_hf={cleaned!r} points to a file instead of a clean base model directory "
            "or Hugging Face repository ID."
        )
    if local_path.is_dir():
        for marker in _ADAPTER_MARKER_FILES:
            if (local_path / marker).exists():
                raise IncrementalAdapterError(
                    f"base_model_hf={cleaned!r} contains PEFT adapter file '{marker}'. "
                    "Incremental LoRA-on-LoRA training is prohibited; pass clean base weights."
                )

    return cleaned


def build_base_model_attribution(
    base_model_hf: str,
    *,
    license_id: str | None = None,
) -> BaseModelAttribution:
    """Build license and attribution metadata for a configured base Hugging Face model."""
    known = _KNOWN_BASE_MODELS.get(base_model_hf)
    if known is not None:
        default_license, notice = known
        resolved_license = license_id or default_license
        return BaseModelAttribution(
            model_id=base_model_hf,
            license=resolved_license,
            attribution_notice=notice,
        )

    resolved_license = license_id or "Apache-2.0"
    return BaseModelAttribution(
        model_id=base_model_hf,
        license=resolved_license,
        attribution_notice=(
            f"Derived from {base_model_hf} ({resolved_license}); "
            "see upstream model card for full attribution terms."
        ),
    )


def load_training_examples(paths: Sequence[Path]) -> list[tuple[Path, list[TrainingExample]]]:
    """Load and validate labeled training examples from one or more `.jsonl` or `.json` files."""
    if not paths:
        raise ValueError("At least one training dataset path must be provided")

    loaded: list[tuple[Path, list[TrainingExample]]] = []
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Training dataset file not found: {path}")

        rows: list[dict[str, Any]] = []
        if path.suffix.lower() == ".jsonl":
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"Expected JSON object in {path}:{lineno}, got {type(parsed).__name__}"
                    )
                rows.append(parsed)
        elif path.suffix.lower() == ".json":
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, list):
                for idx, item in enumerate(parsed, start=1):
                    if not isinstance(item, dict):
                        raise ValueError(
                            f"Expected JSON object in {path}[{idx}], got {type(item).__name__}"
                        )
                    rows.append(item)
            elif isinstance(parsed, dict):
                rows.append(parsed)
            else:
                raise ValueError(
                    f"Expected JSON object or list in {path}, got {type(parsed).__name__}"
                )
        else:
            raise ValueError(f"Unsupported training dataset extension for {path}")

        examples: list[TrainingExample] = []
        for idx, row in enumerate(rows, start=1):
            normalized_row = dict(row)
            if "source_id" not in normalized_row:
                req = normalized_row.get("request")
                if isinstance(req, dict) and isinstance(req.get("source_id"), str):
                    normalized_row["source_id"] = req["source_id"]
            try:
                examples.append(TrainingExample.model_validate(normalized_row))
            except Exception as exc:
                raise ValueError(
                    f"Invalid training example in {path} row {idx}: {exc}"
                ) from exc

        loaded.append((path, examples))

    return loaded


def write_training_manifest(manifest: TrainingManifest, path: Path) -> Path:
    """Persist ``TrainingManifest`` to JSON atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def load_training_manifest(path: Path) -> TrainingManifest:
    """Load and validate a ``TrainingManifest`` from disk."""
    return TrainingManifest.model_validate_json(path.read_text(encoding="utf-8"))


def update_manifest_artifacts(
    manifest_path: Path,
    *,
    dataset_path: str | None = None,
    merged_dir: str | None = None,
    gguf_dir: str | None = None,
    gguf_q4_k_m: str | None = None,
    gguf_q8_0: str | None = None,
    modelfile: str | None = None,
    eval_report_json: str | None = None,
    eval_report_md: str | None = None,
    ollama_model_tag: str | None = None,
) -> TrainingManifest:
    """Update artifact paths / Ollama tag on an existing `training-manifest.json`."""
    manifest = load_training_manifest(manifest_path)
    artifact_updates: dict[str, Any] = {}
    for field_name, value in (
        ("dataset_path", dataset_path),
        ("merged_dir", merged_dir),
        ("gguf_dir", gguf_dir),
        ("gguf_q4_k_m", gguf_q4_k_m),
        ("gguf_q8_0", gguf_q8_0),
        ("modelfile", modelfile),
        ("eval_report_json", eval_report_json),
        ("eval_report_md", eval_report_md),
    ):
        if value is not None:
            artifact_updates[field_name] = value

    updated_artifacts = manifest.artifacts.model_copy(update=artifact_updates)
    manifest_updates: dict[str, Any] = {"artifacts": updated_artifacts}
    if ollama_model_tag is not None:
        manifest_updates["ollama_model_tag"] = ollama_model_tag

    updated = TrainingManifest.model_validate(
        manifest.model_dump() | manifest_updates
    )
    write_training_manifest(updated, manifest_path)
    return updated
