"""Scheduled continual-learning orchestrator (`olive-oil scheduled-train`).

Syncs audited outcomes via the configured feedback adapter into the Replay Buffer,
dispatches the appropriate volume-ladder stage:
  - ``N < 50``: Cold start — few-shot mistake bank refresh + DSPy prompt/exemplar optimization
  - ``50 <= N < min_real_samples_for_lora``: Mid volume — SetFit hook (Ticket #12) + DSPy
  - ``N >= min_real_samples_for_lora``: High volume — Ephemeral cloud GPU full-replay LoRA
    (clean base weights over redacted Replay Buffer + synthetic rare-class anchors)
evaluates candidates against the immutable frozen validation suite, rejects candidates
missing any safety-gate bar, and stages passing candidates for shadow review (with optional
private Hugging Face publish) without ever auto-promoting active production configuration.
"""

from __future__ import annotations

import io
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from olive_oil.adapters import JsonlFeedbackAdapter, PizzaDeliveryAdapter
from olive_oil.adapters.base import OutcomeKind
from olive_oil.cloud_runner import (
    CloudProvider,
    CloudRunOptions,
    CommandExecutor,
    run_cloud_lora_job,
)
from olive_oil.config import OliveOilConfig
from olive_oil.dspy_opt import DSPyOptimizeOptions, run_optimize_dspy, save_prompt_bundle
from olive_oil.eval_suite import EvalRunOptions, run_eval_command
from olive_oil.fewshot import Embedder
from olive_oil.lora_trainer import BackendRunner
from olive_oil.publish import PublishOptions, PublishSummary, PublishUploader, run_publish
from olive_oil.replay import (
    IngestSummary,
    ReplayBufferEntry,
    ingest_records,
    load_replay_buffer,
    replay_buffer_path,
)
from olive_oil.setfit_scorer import SetFitBackend, SetFitTrainOptions, run_train_setfit
from olive_oil.smoke_train import (
    OllamaImporter,
    mock_ollama_importer,
    ollama_cli_importer,
)
from olive_oil.training_manifest import update_manifest_artifacts

__all__ = [
    "COLD_START_MAX_SAMPLES",
    "ScheduledTrainError",
    "ScheduledTrainOptions",
    "ScheduledTrainReport",
    "ShadowStagingManifest",
    "TierHook",
    "TierHookResult",
    "TrainingTier",
    "count_real_audited_outcomes",
    "determine_training_tier",
    "format_scheduled_train_report",
    "run_default_full_replay_lora_hook",
    "run_scheduled_train",
    "shadow_staging_path",
]

COLD_START_MAX_SAMPLES = 50

TrainingTier = Literal["cold_start", "setfit_mid", "full_replay_lora"]
ScheduledStatus = Literal["staged_for_shadow", "rejected", "deferred_hook"]

_SYNTHETIC_TAGS = frozenset({"synthetic", "smoke-synthetic"})


class ScheduledTrainError(RuntimeError):
    """Raised when scheduled training encounters an unrecoverable orchestration error."""


class TierHookResult(BaseModel):
    """Candidate artifact descriptor returned by Ticket #12 / #13 tier hooks."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    candidate_ref: str
    artifact_dir: str
    bundle_path: str | None = None
    bank_path: str | None = None
    setfit_model_path: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ShadowStagingManifest(BaseModel):
    """Staging pointer written under ``<storage.data_dir>/runs/shadow-staging.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    staged_at: str
    tier: TrainingTier
    candidate_run_id: str
    candidate: str
    base_model: str
    bundle_path: str | None = None
    bank_path: str | None = None
    setfit_model_path: str | None = None
    manifest_path: str | None = None
    modelfile: str | None = None
    gguf_q4_k_m: str | None = None
    gguf_q8_0: str | None = None
    artifact_uri: str | None = None
    cloud_audit_log: str | None = None
    hf_published_repo: str | None = None
    eval_report_json: str
    eval_report_md: str
    auto_promoted: Literal[False] = False
    manual_promotion_hint: str


class ScheduledTrainReport(BaseModel):
    """Machine-readable report produced by ``olive-oil scheduled-train``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    generated_at: str
    tier: TrainingTier
    status: ScheduledStatus
    real_audited_count: int = Field(ge=0)
    cold_start_threshold: int = COLD_START_MAX_SAMPLES
    lora_threshold: int
    run_id: str | None = None
    run_dir: str | None = None
    candidate: str | None = None
    bundle_path: str | None = None
    bank_path: str | None = None
    setfit_model_path: str | None = None
    manifest_path: str | None = None
    modelfile: str | None = None
    artifact_uri: str | None = None
    cloud_audit_log: str | None = None
    eval_report_json: str | None = None
    eval_report_md: str | None = None
    eval_passed: bool | None = None
    failed_gates: list[str] = Field(default_factory=list)
    staged_for_shadow: bool = False
    shadow_staging_path: str | None = None
    publish_summary: PublishSummary | None = None
    auto_promoted: Literal[False] = False
    ingest_summary: IngestSummary | None = None
    notes: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class ScheduledTrainOptions:
    """Options controlling ``run_scheduled_train`` and ``olive-oil scheduled-train``."""

    adapter: Literal["none", "pizza-delivery", "jsonl"] = "none"
    source: str | None = None
    artifacts_dir: Path | None = None
    replay_buffer_path: Path | None = None
    eval_suite: str = "frozen"
    public_frozen_dir: Path | None = None
    private_frozen_dir: Path | None = None
    dspy_backend: Literal["auto", "dspy", "local"] = "auto"
    setfit_backend: SetFitBackend = "auto"
    max_exemplars: int = 6
    offline: bool = False
    cold_start_max_samples: int = COLD_START_MAX_SAMPLES
    seed: int = 42
    lora_backend: Literal["hf-peft-trl", "synthetic-mock"] = "hf-peft-trl"
    lora_export_dry_run: bool = False
    ollama_importer_mode: Literal["auto", "cli", "mock"] = "auto"
    cloud_timeout_secs: int | None = None
    lora_epochs: int = 3
    publish_to_hf: bool = False
    publish_dry_run: bool = False


TierHook = Callable[
    [OliveOilConfig, list[ReplayBufferEntry], ScheduledTrainOptions],
    TierHookResult,
]


def shadow_staging_path(config: OliveOilConfig) -> Path:
    """Return ``<storage.data_dir>/runs/shadow-staging.json``."""
    return Path(config.storage.data_dir).expanduser() / "runs" / "shadow-staging.json"


def count_real_audited_outcomes(entries: Sequence[ReplayBufferEntry]) -> int:
    """Count real audited outcomes ``N`` in the Replay Buffer (excluding synthetic/unlabeled)."""
    return sum(
        1
        for entry in entries
        if entry.outcome != OutcomeKind.UNLABELED
        and not (_SYNTHETIC_TAGS & set(entry.tags))
    )


def determine_training_tier(
    real_audited_count: int,
    config: OliveOilConfig,
    *,
    cold_start_max_samples: int = COLD_START_MAX_SAMPLES,
) -> TrainingTier:
    """Map real audited outcome volume ``N`` to its scheduled adaptation tier."""
    lora_min = config.training.min_real_samples_for_lora
    if real_audited_count >= lora_min:
        return "full_replay_lora"
    if real_audited_count >= cold_start_max_samples:
        return "setfit_mid"
    return "cold_start"


def _write_json_atomic(path: Path, model: BaseModel) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(model.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _sync_feedback(
    config: OliveOilConfig,
    options: ScheduledTrainOptions,
    target_buffer: Path,
) -> IngestSummary | None:
    if options.adapter == "none":
        return None

    if options.adapter == "pizza-delivery":
        pd_adapter = PizzaDeliveryAdapter(
            options.source,
            artifacts_dir=options.artifacts_dir,
        )
        source_label = str(pd_adapter.db_path)
        records = pd_adapter.load_records()
    elif options.adapter == "jsonl":
        if not options.source:
            raise ValueError("--source is required when using --adapter jsonl")
        jsonl_adapter = JsonlFeedbackAdapter(options.source)
        source_label = str(jsonl_adapter.path)
        records = jsonl_adapter.load_records()
    else:  # pragma: no cover - guarded by Literal
        raise ValueError(f"Unsupported feedback adapter: {options.adapter}")

    return ingest_records(
        records,
        config,
        adapter_name=options.adapter,
        source_label=source_label,
        buffer_path=target_buffer,
        public_frozen_dir=options.public_frozen_dir,
        private_frozen_dir=options.private_frozen_dir,
        seed=options.seed,
    )


def _stage_passing_candidate(
    config: OliveOilConfig,
    *,
    tier: TrainingTier,
    run_id: str,
    candidate_label: str,
    bundle_path: str | None,
    bank_path: str | None,
    setfit_model_path: str | None,
    eval_report_json: Path,
    eval_report_md: Path,
    manifest_path: str | None = None,
    modelfile: str | None = None,
    gguf_q4_k_m: str | None = None,
    gguf_q8_0: str | None = None,
    artifact_uri: str | None = None,
    cloud_audit_log: str | None = None,
    hf_published_repo: str | None = None,
) -> Path:
    if bundle_path is not None and setfit_model_path is not None:
        hint = (
            "Inspect shadow disagreements, then manually set "
            f'fewshot.prompt_bundle_path = "{bundle_path}" and '
            f'setfit.model_path = "{setfit_model_path}" in olive-oil.toml to promote.'
        )
    elif bundle_path is not None:
        hint = (
            "Inspect shadow disagreements, then manually set "
            f'fewshot.prompt_bundle_path = "{bundle_path}" in olive-oil.toml to promote.'
        )
    elif setfit_model_path is not None:
        hint = (
            "Inspect shadow disagreements, then manually set "
            f'setfit.model_path = "{setfit_model_path}" in olive-oil.toml to promote.'
        )
    else:
        hint = (
            "Inspect shadow disagreements, then manually set "
            f'inference.shadow_model = "{candidate_label}" (and later inference.model) '
            "in olive-oil.toml to promote."
        )

    manifest = ShadowStagingManifest(
        schema_version=1,
        staged_at=datetime.now(UTC).isoformat(),
        tier=tier,
        candidate_run_id=run_id,
        candidate=candidate_label,
        base_model=config.inference.model,
        bundle_path=bundle_path,
        bank_path=bank_path,
        setfit_model_path=setfit_model_path,
        manifest_path=manifest_path,
        modelfile=modelfile,
        gguf_q4_k_m=gguf_q4_k_m,
        gguf_q8_0=gguf_q8_0,
        artifact_uri=artifact_uri,
        cloud_audit_log=cloud_audit_log,
        hf_published_repo=hf_published_repo,
        eval_report_json=str(eval_report_json),
        eval_report_md=str(eval_report_md),
        auto_promoted=False,
        manual_promotion_hint=hint,
    )
    return _write_json_atomic(shadow_staging_path(config), manifest)


def run_default_full_replay_lora_hook(
    config: OliveOilConfig,
    entries: list[ReplayBufferEntry],
    options: ScheduledTrainOptions,
    *,
    cloud_provider: CloudProvider | None = None,
    cloud_executor: CommandExecutor | None = None,
    backend_runner: BackendRunner | None = None,
    ollama_importer: OllamaImporter | None = None,
) -> TierHookResult:
    """Default ``N >= min_real_samples_for_lora`` hook invoking the ephemeral cloud GPU runner."""
    cloud_result = run_cloud_lora_job(
        config,
        CloudRunOptions(
            replay_buffer_path=options.replay_buffer_path,
            backend=options.lora_backend,
            export_dry_run=options.lora_export_dry_run,
            timeout_secs=options.cloud_timeout_secs,
            epochs=options.lora_epochs,
            seed=options.seed,
            public_frozen_dir=options.public_frozen_dir,
            private_frozen_dir=options.private_frozen_dir,
        ),
        replay_entries=entries,
        provider=cloud_provider,
        executor=cloud_executor,
        backend_runner=backend_runner,
    )

    candidate_tag = f"olive-oil-{cloud_result.run_id}:latest"
    modelfile_path = Path(cloud_result.modelfile)
    if ollama_importer is not None:
        import_result = ollama_importer(candidate_tag, modelfile_path)
    else:
        resolved_mode = options.ollama_importer_mode
        if resolved_mode == "auto":
            resolved_mode = (
                "mock"
                if (options.lora_export_dry_run or options.lora_backend == "synthetic-mock")
                else "cli"
            )
        if resolved_mode == "mock":
            import_result = mock_ollama_importer(candidate_tag, modelfile_path)
        else:
            import_result = ollama_cli_importer(candidate_tag, modelfile_path)

    update_manifest_artifacts(
        Path(cloud_result.manifest_path),
        ollama_model_tag=import_result.tag,
    )

    return TierHookResult(
        run_id=cloud_result.run_id,
        candidate_ref=import_result.tag,
        artifact_dir=cloud_result.run_dir,
        details={
            "manifest_path": cloud_result.manifest_path,
            "modelfile": cloud_result.modelfile,
            "gguf_q4_k_m": cloud_result.gguf_q4_k_m,
            "gguf_q8_0": cloud_result.gguf_q8_0,
            "artifact_uri": cloud_result.artifact_uri,
            "cloud_audit_log": cloud_result.audit_log_path,
            "vm_terminated": cloud_result.vm_terminated,
            "provider": cloud_result.provider,
            "instance_type": cloud_result.instance_type,
            "replay_examples_count": cloud_result.replay_examples_count,
            "synthetic_anchor_count": cloud_result.synthetic_anchor_count,
        },
    )


def run_scheduled_train(
    config: OliveOilConfig,
    options: ScheduledTrainOptions,
    *,
    mid_volume_hook: TierHook | None = None,
    lora_hook: TierHook | None = None,
    embedder: Embedder | None = None,
    http_client: httpx.Client | None = None,
    cloud_provider: CloudProvider | None = None,
    cloud_executor: CommandExecutor | None = None,
    backend_runner: BackendRunner | None = None,
    ollama_importer: OllamaImporter | None = None,
    publish_uploader: PublishUploader | None = None,
) -> ScheduledTrainReport:
    """Execute one scheduled training cycle across the volume-based adaptation ladder."""
    target_buffer = (
        options.replay_buffer_path
        if options.replay_buffer_path is not None
        else replay_buffer_path(config)
    )
    ingest_summary = _sync_feedback(config, options, target_buffer)

    entries = load_replay_buffer(target_buffer)
    real_n = count_real_audited_outcomes(entries)
    tier = determine_training_tier(
        real_n,
        config,
        cold_start_max_samples=options.cold_start_max_samples,
    )

    notes: list[str] = []
    run_id: str
    run_dir: Path
    candidate_ref: str
    candidate_label: str
    bundle_path: str | None = None
    bank_path: str | None = None
    setfit_model_path: str | None = None
    manifest_path: str | None = None
    modelfile: str | None = None
    gguf_q4_k_m: str | None = None
    gguf_q8_0: str | None = None
    artifact_uri: str | None = None
    cloud_audit_log: str | None = None

    if tier == "cold_start":
        opt_result = run_optimize_dspy(
            config,
            DSPyOptimizeOptions(
                replay_buffer_path=target_buffer,
                backend=options.dspy_backend,
                max_exemplars=options.max_exemplars,
                offline=options.offline,
                public_frozen_dir=options.public_frozen_dir,
                private_frozen_dir=options.private_frozen_dir,
                seed=options.seed,
            ),
            entries=entries,
            embedder=embedder,
            http_client=http_client,
        )
        run_id = opt_result.run_id
        run_dir = Path(opt_result.run_dir)
        candidate_ref = opt_result.bundle_path
        candidate_label = opt_result.run_id
        bundle_path = opt_result.bundle_path
        bank_path = opt_result.bank_path

    elif tier == "setfit_mid":
        if mid_volume_hook is not None:
            hook_res = mid_volume_hook(config, entries, options)
            run_id = hook_res.run_id
            run_dir = Path(hook_res.artifact_dir).expanduser().resolve()
            candidate_ref = hook_res.candidate_ref
            candidate_label = hook_res.candidate_ref
            bundle_path = hook_res.bundle_path
            bank_path = hook_res.bank_path
            setfit_model_path = hook_res.setfit_model_path
        else:
            opt_result = run_optimize_dspy(
                config,
                DSPyOptimizeOptions(
                    replay_buffer_path=target_buffer,
                    backend=options.dspy_backend,
                    max_exemplars=options.max_exemplars,
                    offline=options.offline,
                    public_frozen_dir=options.public_frozen_dir,
                    private_frozen_dir=options.private_frozen_dir,
                    seed=options.seed,
                ),
                entries=entries,
                embedder=embedder,
                http_client=http_client,
            )
            setfit_result = run_train_setfit(
                config,
                SetFitTrainOptions(
                    replay_buffer_path=target_buffer,
                    backend=options.setfit_backend,
                    offline=options.offline,
                    public_frozen_dir=options.public_frozen_dir,
                    private_frozen_dir=options.private_frozen_dir,
                    seed=options.seed,
                ),
                entries=entries,
                embedder=embedder,
                http_client=http_client,
            )
            linked_bundle = opt_result.bundle.model_copy(
                update={
                    "setfit_artifact_path": setfit_result.artifact_path,
                    "metadata": {
                        **opt_result.bundle.metadata,
                        "setfit_run_id": setfit_result.run_id,
                        "setfit_backend": setfit_result.artifact.backend,
                    },
                }
            )
            save_prompt_bundle(linked_bundle, Path(opt_result.bundle_path))

            run_id = opt_result.run_id
            run_dir = Path(opt_result.run_dir)
            candidate_ref = opt_result.bundle_path
            candidate_label = opt_result.run_id
            bundle_path = opt_result.bundle_path
            bank_path = opt_result.bank_path
            setfit_model_path = setfit_result.artifact_path
            notes.append(
                f"Mid-volume tier trained DSPy ({opt_result.run_id}) and SetFit auxiliary "
                f"risk scorer ({setfit_result.run_id}, backend={setfit_result.artifact.backend})."
            )

    else:  # tier == "full_replay_lora"
        if lora_hook is not None:
            hook_res = lora_hook(config, entries, options)
        else:
            hook_res = run_default_full_replay_lora_hook(
                config,
                entries,
                options,
                cloud_provider=cloud_provider,
                cloud_executor=cloud_executor,
                backend_runner=backend_runner,
                ollama_importer=ollama_importer,
            )
        run_id = hook_res.run_id
        run_dir = Path(hook_res.artifact_dir).expanduser().resolve()
        candidate_ref = hook_res.candidate_ref
        candidate_label = hook_res.candidate_ref
        bundle_path = hook_res.bundle_path
        bank_path = hook_res.bank_path
        setfit_model_path = hook_res.setfit_model_path
        details = hook_res.details
        manifest_path = (
            str(details["manifest_path"]) if details.get("manifest_path") is not None else None
        )
        modelfile = str(details["modelfile"]) if details.get("modelfile") is not None else None
        gguf_q4_k_m = (
            str(details["gguf_q4_k_m"]) if details.get("gguf_q4_k_m") is not None else None
        )
        gguf_q8_0 = str(details["gguf_q8_0"]) if details.get("gguf_q8_0") is not None else None
        artifact_uri = (
            str(details["artifact_uri"]) if details.get("artifact_uri") is not None else None
        )
        cloud_audit_log = (
            str(details["cloud_audit_log"])
            if details.get("cloud_audit_log") is not None
            else None
        )

    # Gate candidate through `olive-oil eval` on the immutable frozen validation suite.
    eval_dir = (run_dir / "eval").resolve()
    eval_json = eval_dir / "eval-report.json"
    eval_md = eval_dir / "eval-report.md"

    eval_stdout = io.StringIO()
    eval_stderr = io.StringIO()
    eval_rc = run_eval_command(
        config.model_copy(deep=True),
        EvalRunOptions(
            candidate=candidate_ref,
            suite=options.eval_suite,
            public_dir=options.public_frozen_dir,
            private_dir=options.private_frozen_dir,
            output_dir=eval_dir,
            output_json=eval_json,
            output_md=eval_md,
            setfit_model=setfit_model_path,
        ),
        stdout=eval_stdout,
        stderr=eval_stderr,
        http_client=http_client,
        embedder=embedder,
    )
    if eval_rc not in (0, 1) or not eval_json.is_file():
        raise ScheduledTrainError(
            f"olive-oil eval failed (exit {eval_rc}): {eval_stderr.getvalue().strip()}"
        )

    eval_data = json.loads(eval_json.read_text(encoding="utf-8"))
    eval_passed = bool(eval_data.get("passed", False))
    raw_failed = eval_data.get("failed_gates", [])
    failed_gates = [str(g) for g in raw_failed] if isinstance(raw_failed, list) else []

    if manifest_path is not None and Path(manifest_path).is_file():
        update_manifest_artifacts(
            Path(manifest_path),
            eval_report_json=str(eval_json),
            eval_report_md=str(eval_md),
        )

    staged_path_str: str | None = None
    publish_summary: PublishSummary | None = None
    if eval_passed:
        status: ScheduledStatus = "staged_for_shadow"
        staged_for_shadow = True

        if options.publish_to_hf and manifest_path is not None:
            publish_summary = run_publish(
                config,
                PublishOptions(
                    manifest_path=Path(manifest_path),
                    eval_report_path=eval_json,
                    private=config.training.hf_private,
                    dry_run=options.publish_dry_run,
                ),
                uploader=publish_uploader,
            )
            notes.append(
                f"Published candidate bundle to Hugging Face repo '{publish_summary.hf_repo}' "
                f"(private={publish_summary.private}, mode={publish_summary.upload.mode})."
            )

        staged_file = _stage_passing_candidate(
            config,
            tier=tier,
            run_id=run_id,
            candidate_label=candidate_label,
            bundle_path=bundle_path,
            bank_path=bank_path,
            setfit_model_path=setfit_model_path,
            eval_report_json=eval_json,
            eval_report_md=eval_md,
            manifest_path=manifest_path,
            modelfile=modelfile,
            gguf_q4_k_m=gguf_q4_k_m,
            gguf_q8_0=gguf_q8_0,
            artifact_uri=artifact_uri,
            cloud_audit_log=cloud_audit_log,
            hf_published_repo=publish_summary.hf_repo if publish_summary is not None else None,
        )
        staged_path_str = str(staged_file)
        notes.append(
            "Candidate cleared all frozen safety-gate bars and was staged for shadow review; "
            "active olive-oil.toml was NOT modified."
        )
    else:
        status = "rejected"
        staged_for_shadow = False
        notes.append(
            f"Candidate rejected by frozen safety gate (failed_gates={failed_gates}); "
            "active configuration and existing shadow staging remain untouched."
        )

    report = ScheduledTrainReport(
        generated_at=datetime.now(UTC).isoformat(),
        tier=tier,
        status=status,
        real_audited_count=real_n,
        cold_start_threshold=options.cold_start_max_samples,
        lora_threshold=config.training.min_real_samples_for_lora,
        run_id=run_id,
        run_dir=str(run_dir),
        candidate=candidate_label,
        bundle_path=bundle_path,
        bank_path=bank_path,
        setfit_model_path=setfit_model_path,
        manifest_path=manifest_path,
        modelfile=modelfile,
        artifact_uri=artifact_uri,
        cloud_audit_log=cloud_audit_log,
        eval_report_json=str(eval_json),
        eval_report_md=str(eval_md),
        eval_passed=eval_passed,
        failed_gates=failed_gates,
        staged_for_shadow=staged_for_shadow,
        shadow_staging_path=staged_path_str,
        publish_summary=publish_summary,
        auto_promoted=False,
        ingest_summary=ingest_summary,
        notes=notes,
    )

    _write_json_atomic(run_dir / "scheduled-train-report.json", report)
    return report


def format_scheduled_train_report(report: ScheduledTrainReport) -> str:
    """Format a ``ScheduledTrainReport`` as concise human-readable text."""
    lines = [
        f"Olive Oil scheduled-train complete: {report.status.upper()}",
        f"- tier:               {report.tier} (real audited N={report.real_audited_count})",
    ]
    if report.run_id:
        lines.append(f"- run_id:             {report.run_id}")
    if report.candidate:
        lines.append(f"- candidate:          {report.candidate}")
    if report.bundle_path:
        lines.append(f"- bundle_path:        {report.bundle_path}")
    if report.bank_path:
        lines.append(f"- bank_path:          {report.bank_path}")
    if report.setfit_model_path:
        lines.append(f"- setfit_model_path:  {report.setfit_model_path}")
    if report.manifest_path:
        lines.append(f"- manifest_path:      {report.manifest_path}")
    if report.modelfile:
        lines.append(f"- modelfile:          {report.modelfile}")
    if report.artifact_uri:
        lines.append(f"- artifact_uri:       {report.artifact_uri}")
    if report.cloud_audit_log:
        lines.append(f"- cloud_audit_log:    {report.cloud_audit_log}")
    if report.eval_report_json:
        gate_str = "PASS" if report.eval_passed else f"FAIL ({', '.join(report.failed_gates)})"
        lines.append(f"- frozen_eval_gate:   {gate_str}")
        lines.append(f"- eval_report_json:   {report.eval_report_json}")
    if report.staged_for_shadow and report.shadow_staging_path:
        lines.append(f"- shadow_staging:     {report.shadow_staging_path}")
    if report.publish_summary is not None:
        lines.append(
            f"- hf_publish:         {report.publish_summary.hf_repo} "
            f"(private={report.publish_summary.private}, mode={report.publish_summary.upload.mode})"
        )
    lines.append("- auto_promoted:      false (active olive-oil.toml untouched)")
    for note in report.notes:
        lines.append(f"  note: {note}")
    return "\n".join(lines) + "\n"
