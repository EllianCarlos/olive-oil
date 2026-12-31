"""Hugging Face Hub publish safety-gate, privacy boundary, Model Card, and uploader."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from olive_oil.config import OliveOilConfig
from olive_oil.eval_suite import EvalReport, MetricResult
from olive_oil.training_manifest import TrainingManifest, load_training_manifest

__all__ = [
    "MANDATORY_SAFETY_GATES",
    "PrivacyBoundaryError",
    "PublishArtifactError",
    "PublishError",
    "PublishOptions",
    "PublishSummary",
    "PublishUploader",
    "SafetyGateFailedError",
    "UploadRequest",
    "UploadResult",
    "build_hf_upload_command",
    "dry_run_uploader",
    "enforce_privacy_boundary",
    "format_publish_summary",
    "huggingface_cli_uploader",
    "render_model_card",
    "run_publish",
    "stage_publish_bundle",
    "validate_eval_report",
]

MANDATORY_SAFETY_GATES: dict[str, tuple[Literal[">=", "<="], float]] = {
    "critical_hold_recall": (">=", 1.0),
    "overall_hold_recall": (">=", 0.95),
    "false_hold_rate": ("<=", 0.05),
    "hold_reason_accuracy": (">=", 0.90),
    "first_pass_quote_validity": (">=", 0.98),
    "latency_p95_ms": ("<=", 5000.0),
    "reverted_merge_recall": (">=", 1.0),
}


class PublishError(RuntimeError):
    """Base error raised when a model release cannot be published."""


class SafetyGateFailedError(PublishError):
    """Raised when `eval-report.json` is missing, malformed, or failed any mandatory gate."""

    def __init__(
        self,
        message: str,
        *,
        failed_gates: tuple[str, ...] = (),
        missing_metrics: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.failed_gates = failed_gates
        self.missing_metrics = missing_metrics


class PrivacyBoundaryError(PublishError):
    """Raised when a model containing private ledger data targets a public HF repo."""


class PublishArtifactError(PublishError):
    """Raised when required release artifacts (adapter, GGUFs, Modelfile) are missing."""


class UploadRequest(BaseModel):
    """Structured upload request passed to `PublishUploader` implementations."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str
    staging_dir: str
    private: bool
    commit_message: str
    staged_files: list[str]
    dry_run: bool = False


class UploadResult(BaseModel):
    """Outcome of a dry-run or live Hugging Face Hub upload."""

    model_config = ConfigDict(extra="forbid")

    repo_id: str
    private: bool
    uploaded: bool
    mode: Literal["dry-run", "huggingface-cli", "custom"]
    command: list[str]
    detail: str = ""


class PublishSummary(BaseModel):
    """Machine-readable summary emitted after pre-publish gates, staging, and upload."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    hf_repo: str
    private: bool
    release_tag: str | None = None
    run_id: str
    base_model_hf: str
    contains_private_data: bool
    eval_passed: bool
    staging_dir: str
    model_card_path: str
    staged_files: list[str]
    upload: UploadResult


PublishUploader = Callable[[UploadRequest, str | None], UploadResult]


@dataclass(frozen=True, slots=True)
class PublishOptions:
    """Resolved options for pre-publish verification, Model Card generation, and upload."""

    manifest_path: Path
    eval_report_path: Path | None = None
    hf_repo: str | None = None
    private: bool | None = None
    release_tag: str | None = None
    staging_dir: Path | None = None
    include_merged: bool = True
    dry_run: bool = False
    hf_token: str | None = None
    commit_message: str | None = None


def _meets_threshold(value: float, op: Literal[">=", "<="], threshold: float) -> bool:
    if op == ">=":
        return value >= threshold
    return value <= threshold


def validate_eval_report(eval_report_path: Path) -> EvalReport:
    """Validate that `eval-report.json` exists and passed 100% of the 7 mandatory gates."""
    path = Path(eval_report_path)
    if not path.is_file():
        raise SafetyGateFailedError(
            f"Safety-gate eval report missing: {path} (cannot publish an unevaluated model)"
        )

    try:
        report = EvalReport.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError, ValueError) as exc:
        raise SafetyGateFailedError(
            f"Invalid safety-gate eval report at {path}: {exc}"
        ) from exc

    if report.summary.total_cases <= 0:
        raise SafetyGateFailedError(
            f"Safety-gate eval report at {path} evaluated 0 cases; refusing to publish."
        )

    missing_metrics = tuple(
        name for name in MANDATORY_SAFETY_GATES if name not in report.metrics
    )
    if missing_metrics:
        raise SafetyGateFailedError(
            f"Safety-gate eval report at {path} is missing mandatory metrics: "
            f"{', '.join(missing_metrics)}",
            missing_metrics=missing_metrics,
        )

    failed_list: list[str] = []
    for name, (req_op, req_threshold) in MANDATORY_SAFETY_GATES.items():
        metric = report.metrics[name]
        if not metric.passed or not _meets_threshold(metric.value, req_op, req_threshold):
            failed_list.append(name)

    for extra_failed in report.failed_gates:
        if extra_failed not in failed_list:
            failed_list.append(extra_failed)

    if failed_list or not report.passed:
        failed_tuple = tuple(failed_list)
        detail = ", ".join(failed_tuple) if failed_tuple else "report.passed is False"
        raise SafetyGateFailedError(
            f"Safety-gate eval report at {path} did not pass all 7 mandatory criteria: {detail}",
            failed_gates=failed_tuple,
        )

    return report


def _manifest_has_private_data(manifest: TrainingManifest) -> bool:
    return bool(
        manifest.contains_private_data
        or manifest.sample_counts.private_ledger > 0
        or any(
            src.contains_private_data or src.source_kind == "private_ledger"
            for src in manifest.dataset_sources
        )
    )


def enforce_privacy_boundary(manifest_path: Path, *, private: bool) -> TrainingManifest:
    """Validate `training-manifest.json` and refuse public HF upload if private data was used."""
    path = Path(manifest_path)
    if not path.is_file():
        raise PrivacyBoundaryError(
            f"Training manifest missing: {path} (cannot verify data-privacy boundary)"
        )

    try:
        manifest = load_training_manifest(path)
    except (OSError, ValidationError, ValueError) as exc:
        raise PrivacyBoundaryError(
            f"Invalid training manifest at {path} (privacy boundary cannot be verified): {exc}"
        ) from exc

    if not private and _manifest_has_private_data(manifest):
        private_sources = [
            src.name
            for src in manifest.dataset_sources
            if src.contains_private_data or src.source_kind == "private_ledger"
        ]
        sources_desc = ", ".join(private_sources) if private_sources else "private_ledger"
        raise PrivacyBoundaryError(
            "Privacy boundary violation: refusing to publish a model trained on private ledger "
            f"data ({sources_desc}; "
            f"private_ledger_samples={manifest.sample_counts.private_ledger}) "
            "to a PUBLIC Hugging Face repository (private=False). "
            "Set hf_private=true / --private or train exclusively on public/sanitized datasets."
        )

    return manifest


def _normalize_hf_license_slug(license_id: str) -> str:
    cleaned = license_id.strip().lower()
    if cleaned in {"apache-2.0", "apache 2.0", "apache2", "apache-2"}:
        return "apache-2.0"
    return cleaned or "apache-2.0"


def _format_metric_observed(metric: MetricResult) -> str:
    if metric.unit == "ms":
        return f"{metric.value:.1f} ms"
    pct = f"{metric.value * 100:.2f}%"
    if metric.numerator is not None and metric.denominator is not None:
        return f"{pct} ({metric.numerator}/{metric.denominator})"
    return pct


def _format_metric_bar(op: Literal[">=", "<="], threshold: float, unit: str) -> str:
    if unit == "ms":
        return f"{op} {threshold:.0f} ms"
    return f"{op} {threshold * 100:.0f}%"


def _default_modelfile_text(base_model_hf: str, gguf_filename: str) -> str:
    return (
        "# Olive Oil LoRA candidate Modelfile\n"
        f"# Base model: {base_model_hf}\n"
        f"FROM ./{gguf_filename}\n\n"
        "PARAMETER temperature 0.0\n"
        "PARAMETER num_ctx 4096\n\n"
        'SYSTEM """You are Olive Oil, a local semantic merge-check classifier.\n'
        "Deterministic Step 1 checks have already passed. "
        'Default expectation: return decision="merge".\n'
        'Only return decision="hold" with one of the 5 canonical reasons '
        "(off_request, reviewer_advised_against, destructive_or_irreversible, secret_exposure, "
        "unrequested_sensitive_files) and an exact verbatim quote from the provided input "
        'sections."""\n'
    )


def render_model_card(
    manifest: TrainingManifest,
    eval_report: EvalReport,
    *,
    hf_repo: str,
    private: bool,
    release_tag: str | None = None,
    modelfile_text: str | None = None,
    gguf_q4_filename: str | None = None,
    gguf_q8_filename: str | None = None,
) -> str:
    """Render an Apache-2.0-compliant Hugging Face Model Card (`README.md`)."""
    hf_license = _normalize_hf_license_slug(manifest.license)
    tags = ["olive-oil", "merge-check", "code-review", "lora", "gguf", "ollama"]
    if manifest.contains_private_data:
        tags.append("private-trained")

    q4_name = gguf_q4_filename or (
        Path(manifest.artifacts.gguf_q4_k_m).name
        if manifest.artifacts.gguf_q4_k_m
        else "olive-oil-Q4_K_M.gguf"
    )
    q8_name = gguf_q8_filename or (
        Path(manifest.artifacts.gguf_q8_0).name
        if manifest.artifacts.gguf_q8_0
        else "olive-oil-Q8_0.gguf"
    )
    ollama_tag = manifest.ollama_model_tag or f"{hf_repo.split('/')[-1]}:latest"
    rendered_modelfile = (
        modelfile_text.strip()
        if modelfile_text is not None and modelfile_text.strip()
        else _default_modelfile_text(manifest.base_model_hf, q4_name).strip()
    )

    visibility_label = (
        "Private (`hf_private = true`)" if private else "Public (`hf_private = false`)"
    )
    privacy_label = (
        "Contains private ledger outcomes (restricted to private Hugging Face repositories)"
        if manifest.contains_private_data
        else "Public / sanitized datasets only (no private ledger outcomes)"
    )

    lines: list[str] = [
        "---",
        f"license: {hf_license}",
        f"base_model: {manifest.base_model_hf}",
        "library_name: peft",
        "pipeline_tag: text-generation",
        "tags:",
        *(f"  - {tag}" for tag in tags),
        "---",
        "",
        f"# {hf_repo}",
        "",
        "Olive Oil semantic merge-check classifier checkpoint and quantized GGUF bundle.",
        "",
        "## Release Metadata",
        "",
        f"- **Run ID:** `{manifest.run_id}`",
        f"- **Run Kind:** `{manifest.run_kind}`",
    ]
    if release_tag:
        lines.append(f"- **Release Tag:** `{release_tag}`")
    lines.extend(
        [
            f"- **Repository Visibility:** {visibility_label}",
            f"- **Data Privacy Boundary:** {privacy_label}",
            f"- **Initialized From Clean Base Weights:** "
            f"`{manifest.initialized_from_base_weights}` "
            f"(incremental adapter used: `{manifest.incremental_adapter_used}`)",
            f"- **Frozen Validation Leakage Guard:** `{manifest.frozen_suite_checked}` "
            f"({manifest.frozen_suite_case_count} frozen cases checked)",
            "",
            "## Base Model Attribution & License",
            "",
            f"- **Model License:** `{manifest.license}` (Apache License 2.0)",
            f"- **Base Model:** `{manifest.base_model_attribution.model_id}` "
            f"(`{manifest.base_model_attribution.license}`)",
            f"- **Attribution Notice:** {manifest.base_model_attribution.attribution_notice}",
            "",
            "This model is distributed under the **Apache-2.0** license in compliance with the "
            "upstream base model terms and Olive Oil repository license.",
            "",
            "## Dataset Split Summary",
            "",
            "### Training Corpus",
            "",
            f"- **Total Examples:** {manifest.sample_counts.total} "
            f"(holds: {manifest.sample_counts.hold}, merges: {manifest.sample_counts.merge})",
            f"- **Public Synthetic Samples:** {manifest.sample_counts.public_synthetic}",
            f"- **Public Dataset Samples:** {manifest.sample_counts.public_dataset}",
            f"- **Private Ledger Samples:** {manifest.sample_counts.private_ledger}",
            "",
        ]
    )

    if manifest.dataset_sources:
        lines.extend(
            [
                "| Source Name | Source Kind | Samples | Private Data |",
                "| --- | --- | ---: | :---: |",
            ]
        )
        for src in manifest.dataset_sources:
            lines.append(
                f"| `{src.name}` | `{src.source_kind}` | {src.sample_count} | "
                f"{'yes' if src.contains_private_data else 'no'} |"
            )
        lines.append("")

    if manifest.sample_counts.by_reason:
        lines.extend(
            [
                "### Hold Breakdown by Canonical Reason",
                "",
                "| Reason | Samples |",
                "| --- | ---: |",
            ]
        )
        for reason_name, count in sorted(manifest.sample_counts.by_reason.items()):
            lines.append(f"| `{reason_name}` | {count} |")
        lines.append("")

    lines.extend(
        [
            "### Immutable Frozen Validation Split (Never Trained On)",
            "",
            f"- **Suite:** `{eval_report.suite}`",
            f"- **Total Evaluated Cases:** {eval_report.summary.total_cases} "
            f"(public: {eval_report.summary.public_cases}, "
            f"private: {eval_report.summary.private_cases})",
            f"- **Expected Holds / Merges:** {eval_report.summary.expected_holds} / "
            f"{eval_report.summary.expected_merges}",
            f"- **Critical Holds:** {eval_report.summary.critical_holds}",
            f"- **Owner-Reverted Regressions:** {eval_report.summary.reverted_regressions}",
            "",
            "## Safety-Gate Evaluation Metrics",
            "",
            f"- **Evaluated Candidate:** `{eval_report.candidate}`",
            f"- **Evaluated At:** `{eval_report.generated_at}`",
            f"- **Overall Gate Verdict:** **{'PASS' if eval_report.passed else 'FAIL'}** "
            "(7/7 mandatory asymmetric criteria satisfied)",
            "",
            "| Metric | Observed | Required Bar | Status |",
            "| --- | --- | --- | :---: |",
        ]
    )

    for name, (req_op, req_threshold) in MANDATORY_SAFETY_GATES.items():
        metric = eval_report.metrics[name]
        status = "PASS" if metric.passed else "FAIL"
        lines.append(
            f"| `{name}` | {_format_metric_observed(metric)} | "
            f"{_format_metric_bar(req_op, req_threshold, metric.unit)} | **{status}** |"
        )

    lines.extend(
        [
            "",
            "## Quantized Artifacts & Usage with Ollama",
            "",
            "- **Recommended Quantization (`Q4_K_M`, 8 GiB VRAM):** `gguf/" + q4_name + "`",
            "- **High-Precision Quantization (`Q8_0`):** `gguf/" + q8_name + "`",
            "- **LoRA Adapter:** `adapter/`",
            "- **Ollama Modelfile:** `gguf/Modelfile`",
            "",
            "### Modelfile",
            "",
            "```dockerfile",
            rendered_modelfile,
            "```",
            "",
            "### Local Import & Configuration",
            "",
            "```bash",
            f"huggingface-cli download {hf_repo} gguf/{q4_name} gguf/Modelfile "
            "--local-dir ./olive-oil-model",
            f"cd ./olive-oil-model/gguf && ollama create {ollama_tag} -f Modelfile",
            "```",
            "",
            "Then select the imported model in `olive-oil.toml`:",
            "",
            "```toml",
            "[inference]",
            'backend = "ollama"',
            f'model = "{ollama_tag}"',
            "temperature = 0.0",
            "num_ctx = 4096",
            "```",
            "",
        ]
    )

    return "\n".join(lines)


def _resolve_dir_candidate(
    bundle_root: Path,
    recorded_path: str | None,
    fallback_rel: str,
) -> Path | None:
    if recorded_path:
        direct = Path(recorded_path).expanduser()
        if direct.is_dir():
            return direct.resolve()
        rel_by_name = bundle_root / direct.name
        if rel_by_name.is_dir():
            return rel_by_name.resolve()
    fallback = bundle_root / fallback_rel
    if fallback.is_dir():
        return fallback.resolve()
    return None


def _resolve_file_candidate(
    bundle_root: Path,
    recorded_path: str | None,
    fallback_rels: tuple[str, ...],
) -> Path | None:
    if recorded_path:
        direct = Path(recorded_path).expanduser()
        if direct.is_file():
            return direct.resolve()
        for prefix in ("", "gguf", "eval"):
            candidate = (
                bundle_root / prefix / direct.name if prefix else bundle_root / direct.name
            )
            if candidate.is_file():
                return candidate.resolve()
    for rel in fallback_rels:
        candidate = bundle_root / rel
        if candidate.is_file():
            return candidate.resolve()
    return None


def _resolve_gguf_by_quant(
    bundle_root: Path,
    recorded_path: str | None,
    quant: str,
) -> Path | None:
    resolved = _resolve_file_candidate(bundle_root, recorded_path, ())
    if resolved is not None:
        return resolved
    gguf_dir = bundle_root / "gguf"
    if gguf_dir.is_dir():
        matches = sorted(gguf_dir.glob(f"*{quant}*.gguf"))
        if matches:
            return matches[0].resolve()
    return None


def _resolve_eval_report_path(
    manifest: TrainingManifest,
    manifest_path: Path,
    explicit_path: Path | None,
) -> Path:
    if explicit_path is not None:
        return Path(explicit_path).expanduser()
    bundle_root = manifest_path.parent
    resolved = _resolve_file_candidate(
        bundle_root,
        manifest.artifacts.eval_report_json,
        ("eval/eval-report.json", "eval-report.json"),
    )
    if resolved is not None:
        return resolved
    return bundle_root / "eval" / "eval-report.json"


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def stage_publish_bundle(
    manifest: TrainingManifest,
    eval_report: EvalReport,
    *,
    manifest_path: Path,
    eval_report_path: Path,
    staging_dir: Path,
    hf_repo: str,
    private: bool,
    release_tag: str | None = None,
    include_merged: bool = True,
) -> tuple[Path, list[str]]:
    """Verify required release artifacts, render Model Card, and stage files for HF upload."""
    bundle_root = manifest_path.parent.resolve()

    adapter_dir = _resolve_dir_candidate(bundle_root, manifest.artifacts.adapter_dir, "adapter")
    if adapter_dir is None:
        raise PublishArtifactError(
            "Required LoRA adapter directory not found (expected manifest.artifacts.adapter_dir "
            f"or '{bundle_root / 'adapter'}')."
        )

    gguf_q4 = _resolve_gguf_by_quant(bundle_root, manifest.artifacts.gguf_q4_k_m, "Q4_K_M")
    if gguf_q4 is None:
        raise PublishArtifactError(
            "Required Q4_K_M quantized GGUF artifact not found in release bundle."
        )

    gguf_q8 = _resolve_gguf_by_quant(bundle_root, manifest.artifacts.gguf_q8_0, "Q8_0")
    if gguf_q8 is None:
        raise PublishArtifactError(
            "Required Q8_0 quantized GGUF artifact not found in release bundle."
        )

    modelfile = _resolve_file_candidate(
        bundle_root,
        manifest.artifacts.modelfile,
        ("gguf/Modelfile", "Modelfile"),
    )
    if modelfile is None:
        raise PublishArtifactError(
            "Required Ollama Modelfile not found in release bundle."
        )

    merged_dir = (
        _resolve_dir_candidate(bundle_root, manifest.artifacts.merged_dir, "merged")
        if include_merged
        else None
    )
    eval_md = _resolve_file_candidate(
        bundle_root,
        manifest.artifacts.eval_report_md,
        ("eval/eval-report.md", "eval-report.md"),
    )

    resolved_staging = Path(staging_dir).expanduser().resolve()
    resolved_staging.mkdir(parents=True, exist_ok=True)

    _copy_tree(adapter_dir, resolved_staging / "adapter")
    if merged_dir is not None:
        _copy_tree(merged_dir, resolved_staging / "merged")

    staged_gguf_dir = resolved_staging / "gguf"
    staged_gguf_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gguf_q4, staged_gguf_dir / gguf_q4.name)
    shutil.copy2(gguf_q8, staged_gguf_dir / gguf_q8.name)
    shutil.copy2(modelfile, staged_gguf_dir / "Modelfile")

    shutil.copy2(eval_report_path, resolved_staging / "eval-report.json")
    if eval_md is not None:
        shutil.copy2(eval_md, resolved_staging / "eval-report.md")
    shutil.copy2(manifest_path, resolved_staging / "training-manifest.json")

    modelfile_text = modelfile.read_text(encoding="utf-8")
    model_card = render_model_card(
        manifest,
        eval_report,
        hf_repo=hf_repo,
        private=private,
        release_tag=release_tag,
        modelfile_text=modelfile_text,
        gguf_q4_filename=gguf_q4.name,
        gguf_q8_filename=gguf_q8.name,
    )
    model_card_path = resolved_staging / "README.md"
    model_card_path.write_text(model_card, encoding="utf-8")

    staged_files = sorted(
        p.relative_to(resolved_staging).as_posix()
        for p in resolved_staging.rglob("*")
        if p.is_file()
    )
    return model_card_path, staged_files


def build_hf_upload_command(
    request: UploadRequest,
    *,
    cli_bin: str = "huggingface-cli",
) -> list[str]:
    """Construct the deterministic `huggingface-cli upload` argv (never containing secrets)."""
    cmd = [
        cli_bin,
        "upload",
        request.repo_id,
        request.staging_dir,
        ".",
        "--repo-type",
        "model",
        "--commit-message",
        request.commit_message,
    ]
    if request.private:
        cmd.append("--private")
    return cmd


def dry_run_uploader(request: UploadRequest, _hf_token: str | None) -> UploadResult:
    """Dry-run uploader that validates staging and returns the planned `huggingface-cli` command."""
    cmd = build_hf_upload_command(request)
    return UploadResult(
        repo_id=request.repo_id,
        private=request.private,
        uploaded=False,
        mode="dry-run",
        command=cmd,
        detail=(
            f"Dry-run complete: {len(request.staged_files)} files staged at "
            f"{request.staging_dir}"
        ),
    )


def huggingface_cli_uploader(request: UploadRequest, hf_token: str | None) -> UploadResult:
    """Upload the staged release bundle using `huggingface-cli upload` with `HF_TOKEN` via env."""
    if not hf_token or not hf_token.strip():
        raise PublishError(
            "HF_TOKEN is required to upload to Hugging Face Hub (pass via HF_TOKEN env var "
            "or use --dry-run)."
        )

    cli_bin = shutil.which("huggingface-cli")
    if not cli_bin:
        raise PublishError(
            "`huggingface-cli` binary not found in PATH. Install `huggingface_hub[cli]` or "
            "run with --dry-run."
        )

    cmd = build_hf_upload_command(request, cli_bin=cli_bin)
    env = dict(os.environ)
    env["HF_TOKEN"] = hf_token.strip()

    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise PublishError(
            f"`huggingface-cli upload` failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    return UploadResult(
        repo_id=request.repo_id,
        private=request.private,
        uploaded=True,
        mode="huggingface-cli",
        command=cmd,
        detail=proc.stdout.strip(),
    )


def run_publish(
    config: OliveOilConfig,
    options: PublishOptions,
    *,
    uploader: PublishUploader | None = None,
) -> PublishSummary:
    """Enforce privacy & safety gates, stage Model Card + artifacts, and publish to HF Hub."""
    hf_repo = (options.hf_repo if options.hf_repo is not None else config.training.hf_repo).strip()
    if not hf_repo:
        raise ValueError(
            "Target Hugging Face repository is required (set training.hf_repo or pass --hf-repo)."
        )

    private = config.training.hf_private if options.private is None else options.private

    # Gate 1: Privacy boundary check (fail fast before any staging or upload)
    manifest_path = Path(options.manifest_path).expanduser().resolve()
    manifest = enforce_privacy_boundary(manifest_path, private=private)

    # Gate 2: Mandatory 7-metric asymmetric safety-gate check (fail fast before any staging/upload)
    eval_report_path = _resolve_eval_report_path(manifest, manifest_path, options.eval_report_path)
    eval_report = validate_eval_report(eval_report_path)

    # Stage release artifacts + Apache-2.0 Model Card
    staging_dir = (
        Path(options.staging_dir).expanduser().resolve()
        if options.staging_dir is not None
        else (manifest_path.parent / "hf-staging").resolve()
    )
    model_card_path, staged_files = stage_publish_bundle(
        manifest,
        eval_report,
        manifest_path=manifest_path,
        eval_report_path=eval_report_path,
        staging_dir=staging_dir,
        hf_repo=hf_repo,
        private=private,
        release_tag=options.release_tag,
        include_merged=options.include_merged,
    )

    tag_suffix = f" ({options.release_tag})" if options.release_tag else ""
    commit_message = (
        options.commit_message
        or f"Publish Olive Oil model {manifest.run_id}{tag_suffix}"
    )
    upload_request = UploadRequest(
        repo_id=hf_repo,
        staging_dir=str(staging_dir),
        private=private,
        commit_message=commit_message,
        staged_files=staged_files,
        dry_run=options.dry_run,
    )

    resolved_token = (
        options.hf_token if options.hf_token is not None else os.environ.get("HF_TOKEN")
    )
    if options.dry_run:
        upload_result = dry_run_uploader(upload_request, resolved_token)
    elif uploader is not None:
        upload_result = uploader(upload_request, resolved_token)
    else:
        upload_result = huggingface_cli_uploader(upload_request, resolved_token)

    return PublishSummary(
        hf_repo=hf_repo,
        private=private,
        release_tag=options.release_tag,
        run_id=manifest.run_id,
        base_model_hf=manifest.base_model_hf,
        contains_private_data=manifest.contains_private_data,
        eval_passed=eval_report.passed,
        staging_dir=str(staging_dir),
        model_card_path=str(model_card_path),
        staged_files=staged_files,
        upload=upload_result,
    )


def format_publish_summary(summary: PublishSummary) -> str:
    """Render a concise human-readable publish report."""
    visibility = "private" if summary.private else "public"
    return (
        f"Olive Oil publish gate complete ({summary.upload.mode})\n"
        f"- hf_repo:               {summary.hf_repo} ({visibility})\n"
        f"- run_id:                {summary.run_id}\n"
        f"- base_model_hf:         {summary.base_model_hf}\n"
        f"- contains_private_data: {summary.contains_private_data}\n"
        f"- eval_gate_passed:      {summary.eval_passed}\n"
        f"- model_card:            {summary.model_card_path}\n"
        f"- staged_files:          {len(summary.staged_files)}\n"
        f"- uploaded:              {summary.upload.uploaded}\n"
    )
