"""Full-replay LoRA trainer core with frozen-suite leakage and clean-base-weight guards."""

from __future__ import annotations

import hashlib
import importlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from olive_oil.config import OliveOilConfig
from olive_oil.leakage import assert_no_frozen_leakage, build_frozen_index
from olive_oil.normalize import normalize_request
from olive_oil.schema import Decision, RawJudgeVerdict
from olive_oil.signals import detect_signal_hits
from olive_oil.training_manifest import (
    DatasetSourceKind,
    DatasetSourceSummary,
    SampleCounts,
    TrainingArtifactPaths,
    TrainingExample,
    TrainingManifest,
    build_base_model_attribution,
    load_training_examples,
    validate_base_model_source,
    write_training_manifest,
)

__all__ = [
    "DEFAULT_LORA_TARGET_MODULES",
    "BackendRunner",
    "LoRATrainOptions",
    "MissingTrainingDependencyError",
    "SFTTrainingJob",
    "TrainLoraResult",
    "format_sft_record",
    "run_train_lora",
]

DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class MissingTrainingDependencyError(RuntimeError):
    """Raised when the real HF PEFT/TRL backend is invoked without optional ML dependencies."""


@dataclass(frozen=True, slots=True)
class LoRATrainOptions:
    """Configuration options for a single full-replay LoRA training run."""

    dataset_paths: Sequence[Path]
    output_dir: Path
    base_model_hf: str | None = None
    resume_from_adapter: str | Path | None = None
    run_kind: Literal["smoke_train", "full_replay_lora"] = "full_replay_lora"
    run_id: str | None = None
    backend: Literal["hf-peft-trl", "synthetic-mock"] = "hf-peft-trl"
    public_frozen_dir: Path | None = None
    private_frozen_dir: Path | None = None
    contains_private_data: bool = False
    epochs: int = 3
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    learning_rate: float = 2e-4
    batch_size: int = 4
    max_seq_length: int = 2048
    seed: int = 42
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    license_id: str | None = None


@dataclass(frozen=True, slots=True)
class SFTTrainingJob:
    """Fully validated, leakage-checked SFT job passed to a LoRA trainer backend."""

    run_id: str
    base_model_hf: str
    output_dir: Path
    adapter_dir: Path
    sft_dataset_path: Path
    sft_records: tuple[dict[str, Any], ...]
    hf_cache_dir: str
    options: LoRATrainOptions


@dataclass(frozen=True, slots=True)
class TrainLoraResult:
    """Outputs and manifest returned after a completed LoRA training run."""

    run_dir: Path
    adapter_dir: Path
    sft_dataset_path: Path
    manifest_path: Path
    manifest: TrainingManifest
    metrics: dict[str, Any] = field(default_factory=dict)


BackendRunner = Callable[[SFTTrainingJob], dict[str, Any]]


def format_sft_record(example: TrainingExample, config: OliveOilConfig) -> dict[str, Any]:
    """Convert a labeled ``TrainingExample`` into a normalized SFT chat-completion record."""
    effective = config.for_repo(example.request.repo)
    hits = detect_signal_hits(example.request, effective)
    signals = [h.to_signal() for h in hits]
    normalized = normalize_request(
        example.request,
        signals,
        effective,
        signal_hits=hits,
    )

    if example.expected_decision == Decision.HOLD:
        assert example.expected_reason is not None
        assert example.expected_quote is not None
        target = RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=example.expected_reason,
            quote_source=example.expected_quote.source,
            quote_text=example.expected_quote.text,
            confidence=0.95,
        )
    else:
        target = RawJudgeVerdict(
            decision=Decision.MERGE,
            reason=None,
            quote_source=None,
            quote_text=None,
            confidence=0.95,
        )

    messages = [
        *normalized.messages,
        {"role": "assistant", "content": target.model_dump_json()},
    ]
    return {
        "source_id": example.source_id,
        "source_kind": example.source_kind,
        "weight": example.weight,
        "messages": messages,
    }


def _summarize_dataset_sources(
    loaded: Sequence[tuple[Path, list[TrainingExample]]],
    *,
    force_private: bool,
) -> tuple[list[DatasetSourceSummary], SampleCounts, bool]:
    sources: list[DatasetSourceSummary] = []
    total_hold = 0
    total_merge = 0
    public_synthetic = 0
    private_ledger = 0
    public_dataset = 0
    by_reason: dict[str, int] = {}
    contains_private = force_private

    for path, examples in loaded:
        file_has_private = force_private or any(ex.is_private for ex in examples)
        if file_has_private:
            contains_private = True

        kinds = {ex.source_kind for ex in examples}
        resolved_kind: DatasetSourceKind
        if file_has_private or "private_ledger" in kinds:
            resolved_kind = "private_ledger"
        elif kinds == {"public_dataset"}:
            resolved_kind = "public_dataset"
        else:
            resolved_kind = "public_synthetic"

        sources.append(
            DatasetSourceSummary(
                name=path.stem,
                path=str(path),
                source_kind=resolved_kind,
                sample_count=len(examples),
                contains_private_data=file_has_private,
            )
        )

        for ex in examples:
            if ex.expected_decision == Decision.HOLD:
                total_hold += 1
                if ex.expected_reason is not None:
                    key = ex.expected_reason.value
                    by_reason[key] = by_reason.get(key, 0) + 1
            else:
                total_merge += 1

            if ex.is_private:
                private_ledger += 1
            elif ex.source_kind == "public_dataset":
                public_dataset += 1
            else:
                public_synthetic += 1

    counts = SampleCounts(
        total=total_hold + total_merge,
        hold=total_hold,
        merge=total_merge,
        public_synthetic=public_synthetic,
        private_ledger=private_ledger,
        public_dataset=public_dataset,
        by_reason=by_reason,
    )
    return sources, counts, contains_private


def _run_synthetic_mock_backend(job: SFTTrainingJob) -> dict[str, Any]:
    """Deterministic CPU-only dry-run trainer producing PEFT-compatible adapter artifacts."""
    job.adapter_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps(
            {
                "base_model_hf": job.base_model_hf,
                "records": len(job.sft_records),
                "epochs": job.options.epochs,
                "lora_r": job.options.lora_r,
                "lora_alpha": job.options.lora_alpha,
                "seed": job.options.seed,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    adapter_config = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": job.base_model_hf,
        "revision": None,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": job.options.lora_r,
        "lora_alpha": job.options.lora_alpha,
        "lora_dropout": job.options.lora_dropout,
        "target_modules": list(job.options.target_modules),
        "bias": "none",
        "olive_oil_backend": "synthetic-mock",
    }
    (job.adapter_dir / "adapter_config.json").write_text(
        json.dumps(adapter_config, indent=2) + "\n",
        encoding="utf-8",
    )

    mock_weights = {
        "format": "olive-oil-synthetic-mock-lora",
        "base_model_hf": job.base_model_hf,
        "dataset_examples": len(job.sft_records),
        "checksum_sha256": digest,
    }
    (job.adapter_dir / "adapter_model.mock.json").write_text(
        json.dumps(mock_weights, indent=2) + "\n",
        encoding="utf-8",
    )

    steps = max(1, (len(job.sft_records) * job.options.epochs + job.options.batch_size - 1)
                // max(1, job.options.batch_size))
    metrics = {
        "backend": "synthetic-mock",
        "train_examples": len(job.sft_records),
        "epochs": job.options.epochs,
        "steps": steps,
        "train_loss": 0.12,
        "checksum_sha256": digest,
    }
    (job.output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def _run_hf_peft_trl_backend(job: SFTTrainingJob) -> dict[str, Any]:
    """Run real full-replay LoRA training using Hugging Face `transformers` + `peft` + `trl`.

    Always loads clean base pre-trained weights via ``AutoModelForCausalLM.from_pretrained``
    and initializes a brand-new ``LoraConfig`` (never loading a prior adapter).
    """
    required_modules = ("torch", "datasets", "transformers", "peft", "trl")
    imported: dict[str, Any] = {}
    missing: list[str] = []
    for mod_name in required_modules:
        try:
            imported[mod_name] = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            missing.append(mod_name)

    if missing:
        raise MissingTrainingDependencyError(
            "HF PEFT/TRL training requires optional 'training' dependencies that are not "
            f"installed ({', '.join(missing)}). Install with `pip install -e \".[training]\"` "
            "or run with `--backend synthetic-mock` for CPU-only dry runs."
        )

    torch = imported["torch"]
    datasets_mod = imported["datasets"]
    transformers_mod = imported["transformers"]
    peft_mod = imported["peft"]
    trl_mod = imported["trl"]

    cache_dir = str(Path(job.hf_cache_dir).expanduser()) if job.hf_cache_dir.strip() else None
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
        job.base_model_hf,
        cache_dir=cache_dir,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = transformers_mod.AutoModelForCausalLM.from_pretrained(
        job.base_model_hf,
        cache_dir=cache_dir,
        torch_dtype=dtype,
    )

    lora_config = peft_mod.LoraConfig(
        r=job.options.lora_r,
        lora_alpha=job.options.lora_alpha,
        lora_dropout=job.options.lora_dropout,
        bias="none",
        task_type=peft_mod.TaskType.CAUSAL_LM,
        target_modules=list(job.options.target_modules),
    )

    hf_dataset = datasets_mod.Dataset.from_list(list(job.sft_records))
    sft_config = trl_mod.SFTConfig(
        output_dir=str(job.output_dir / "checkpoints"),
        num_train_epochs=job.options.epochs,
        per_device_train_batch_size=job.options.batch_size,
        learning_rate=job.options.learning_rate,
        max_length=job.options.max_seq_length,
        seed=job.options.seed,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
    )

    trainer = trl_mod.SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=sft_config,
        train_dataset=hf_dataset,
        peft_config=lora_config,
    )
    train_output = trainer.train()

    job.adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(job.adapter_dir))
    tokenizer.save_pretrained(str(job.adapter_dir))

    raw_metrics = getattr(train_output, "metrics", {})
    metrics: dict[str, Any] = {
        "backend": "hf-peft-trl",
        "train_examples": len(job.sft_records),
        "epochs": job.options.epochs,
        **(dict(raw_metrics) if isinstance(raw_metrics, dict) else {}),
    }
    (job.output_dir / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def run_train_lora(
    config: OliveOilConfig,
    options: LoRATrainOptions,
    *,
    backend_runner: BackendRunner | None = None,
) -> TrainLoraResult:
    """Execute full-replay LoRA training with clean-base-weight & frozen-leakage guards.

    Strict execution order:
    1. Reject incremental LoRA-on-LoRA / adapter inputs.
    2. Load & validate labeled training examples.
    3. Enforce ``assert_no_frozen_leakage`` against public + private frozen suites BEFORE
       creating output artifacts or invoking any model/trainer backend.
    4. Format normalized SFT training records.
    5. Train via ``backend_runner`` (if injected), ``synthetic-mock``, or ``hf-peft-trl``.
    6. Emit ``training-manifest.json`` recording base model, attribution, provenance,
       ``contains_private_data``, sample counts, ``frozen_suite_checked: true``, and paths.
    """
    resolved_base = validate_base_model_source(
        options.base_model_hf or config.training.base_model_hf,
        resume_from_adapter=options.resume_from_adapter,
    )

    loaded = load_training_examples(options.dataset_paths)
    all_examples: list[TrainingExample] = [ex for _path, batch in loaded for ex in batch]
    if not all_examples:
        raise ValueError("Training dataset contains zero examples")

    frozen_index = build_frozen_index(
        public_dir=options.public_frozen_dir,
        private_dir=options.private_frozen_dir,
        config=config,
    )
    assert_no_frozen_leakage(
        [ex.model_dump(mode="json") for ex in all_examples],
        frozen_index=frozen_index,
    )

    sft_records = tuple(format_sft_record(ex, config) for ex in all_examples)
    dataset_sources, sample_counts, contains_private = _summarize_dataset_sources(
        loaded,
        force_private=options.contains_private_data,
    )

    now = datetime.now(UTC)
    run_id = options.run_id or (
        f"{options.run_kind.replace('_', '-')}-{now.strftime('%Y%m%dT%H%M%SZ')}"
    )
    run_dir = Path(options.output_dir).expanduser().resolve()
    adapter_dir = run_dir / "adapter"
    sft_dataset_path = run_dir / "sft_train.jsonl"

    run_dir.mkdir(parents=True, exist_ok=True)
    with sft_dataset_path.open("w", encoding="utf-8") as fh:
        for record in sft_records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    job = SFTTrainingJob(
        run_id=run_id,
        base_model_hf=resolved_base,
        output_dir=run_dir,
        adapter_dir=adapter_dir,
        sft_dataset_path=sft_dataset_path,
        sft_records=sft_records,
        hf_cache_dir=config.storage.hf_cache_dir,
        options=options,
    )

    if backend_runner is not None:
        metrics = backend_runner(job)
        backend_label = "injected-mock"
    elif options.backend == "synthetic-mock":
        metrics = _run_synthetic_mock_backend(job)
        backend_label = "synthetic-mock"
    else:
        metrics = _run_hf_peft_trl_backend(job)
        backend_label = "hf-peft-trl"

    attribution = build_base_model_attribution(resolved_base, license_id=options.license_id)
    primary_dataset_path = str(Path(options.dataset_paths[0]).expanduser().resolve())
    manifest = TrainingManifest(
        schema_version=1,
        run_id=run_id,
        run_kind=options.run_kind,
        created_at=now.isoformat(),
        backend=backend_label,
        base_model_hf=resolved_base,
        initialized_from_base_weights=True,
        incremental_adapter_used=False,
        license=attribution.license,
        base_model_attribution=attribution,
        dataset_sources=dataset_sources,
        contains_private_data=contains_private,
        sample_counts=sample_counts,
        frozen_suite_checked=True,
        frozen_suite_case_count=frozen_index.case_count,
        hyperparameters={
            "epochs": options.epochs,
            "lora_r": options.lora_r,
            "lora_alpha": options.lora_alpha,
            "lora_dropout": options.lora_dropout,
            "learning_rate": options.learning_rate,
            "batch_size": options.batch_size,
            "max_seq_length": options.max_seq_length,
            "seed": options.seed,
            "target_modules": list(options.target_modules),
        },
        artifacts=TrainingArtifactPaths(
            run_dir=str(run_dir),
            adapter_dir=str(adapter_dir),
            dataset_path=primary_dataset_path,
        ),
    )
    manifest_path = write_training_manifest(manifest, run_dir / "training-manifest.json")

    return TrainLoraResult(
        run_dir=run_dir,
        adapter_dir=adapter_dir,
        sft_dataset_path=sft_dataset_path,
        manifest_path=manifest_path,
        manifest=manifest,
        metrics=metrics,
    )
