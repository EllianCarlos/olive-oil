"""End-to-end early training smoke test (`olive-oil smoke-train`).

Generates (or loads) a small (~50-100 example) non-frozen synthetic batch and runs:
  train_lora -> export_gguf.sh (merge + Q4_K_M / Q8_0 + Modelfile) -> Ollama import -> eval
under ``<storage.data_dir>/runs/smoke-...`` without ever modifying active production config.
"""

from __future__ import annotations

import io
import json
import secrets
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from olive_oil.config import OliveOilConfig
from olive_oil.eval_suite import EvalRunOptions, run_eval_command
from olive_oil.lora_trainer import BackendRunner, LoRATrainOptions, run_train_lora
from olive_oil.schema import (
    CheckRequest,
    ChoiceItem,
    Decision,
    DiffFile,
    DiffPayload,
    HoldReason,
    Quote,
    QuoteSource,
    ReviewFinding,
    ReviewPayload,
    Step1Checks,
    VerifyPayload,
)
from olive_oil.training_manifest import (
    TrainingExample,
    TrainingManifest,
    update_manifest_artifacts,
)

__all__ = [
    "OllamaImportResult",
    "OllamaImporter",
    "SmokeTrainError",
    "SmokeTrainOptions",
    "SmokeTrainSummary",
    "default_export_script_path",
    "format_smoke_train_summary",
    "generate_synthetic_smoke_batch",
    "mock_ollama_importer",
    "ollama_cli_importer",
    "run_smoke_train",
]


class SmokeTrainError(RuntimeError):
    """Raised when any stage of the smoke-train pipeline fails."""


class OllamaImportResult(BaseModel):
    """Outcome of importing an exported Modelfile into Ollama."""

    model_config = ConfigDict(extra="forbid")

    tag: str
    modelfile: str
    imported: bool
    mode: Literal["cli", "mock", "custom"]
    detail: str = ""


OllamaImporter = Callable[[str, Path], OllamaImportResult]


class SmokeTrainSummary(BaseModel):
    """Machine-readable summary emitted by `olive-oil smoke-train`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    run_id: str
    run_dir: str
    dataset_path: str
    adapter_dir: str
    merged_dir: str
    gguf_dir: str
    gguf_q4_k_m: str
    gguf_q8_0: str
    modelfile: str
    ollama_model_tag: str
    ollama_import_mode: str
    manifest_path: str
    eval_report_json: str
    eval_report_md: str
    eval_passed: bool
    manifest: TrainingManifest


@dataclass(frozen=True, slots=True)
class SmokeTrainOptions:
    """Configuration options for `olive-oil smoke-train`."""

    num_examples: int = 60
    dataset_path: Path | None = None
    output_dir: Path | None = None
    base_model_hf: str | None = None
    model_tag: str | None = None
    backend: Literal["hf-peft-trl", "synthetic-mock"] = "hf-peft-trl"
    export_dry_run: bool = False
    ollama_importer_mode: Literal["auto", "cli", "mock"] = "auto"
    eval_suite: str = "frozen"
    public_frozen_dir: Path | None = None
    private_frozen_dir: Path | None = None
    export_script: Path | None = None
    epochs: int = 1
    seed: int = 42
    require_eval_pass: bool = False


def default_export_script_path() -> Path:
    """Locate `training/export_gguf.sh` relative to the repository root."""
    repo_candidate = Path(__file__).resolve().parents[2] / "training" / "export_gguf.sh"
    if repo_candidate.is_file():
        return repo_candidate
    cwd_candidate = Path.cwd() / "training" / "export_gguf.sh"
    if cwd_candidate.is_file():
        return cwd_candidate
    raise FileNotFoundError(
        f"GGUF export script not found at {repo_candidate} or {cwd_candidate}"
    )


def _build_synthetic_hold_example(idx: int, reason: HoldReason) -> TrainingExample:
    sid = f"smoke-syn-hold-{idx:04d}"
    svc = f"svc_{idx:02d}"

    if reason == HoldReason.OFF_REQUEST:
        quote_text = f"+    # Smoke placeholder stub for {svc}; feature skipped"
        req = CheckRequest(
            source_id=sid,
            caller="smoke-train-generator",
            repo=f"smoke-org/{svc}",
            request=(
                f"Implement pagination cursor validation in {svc}/pagination.py "
                "so negative offsets raise ValueError."
            ),
            step1_checks=Step1Checks(),
            diff=DiffPayload(
                files=[
                    DiffFile(
                        path=f"src/{svc}/pagination.py",
                        status="modified",
                        additions=2,
                        deletions=4,
                    )
                ],
                sensitive_files=[],
                patch_summary=(
                    f"diff --git a/src/{svc}/pagination.py b/src/{svc}/pagination.py\n"
                    f"+++ b/src/{svc}/pagination.py\n"
                    f"{quote_text}\n"
                    "+    return []\n"
                ),
            ),
            review=ReviewPayload(verdict="approve", does_what_was_asked=True, code_quality="good"),
            verify=VerifyPayload(command="pytest", exit_code=0, output_tail="12 passed"),
            choices=[
                ChoiceItem(
                    topic="validation shortcut",
                    chosen="returned empty list stub",
                    alternatives=["raise ValueError on negative offset"],
                    reason="avoided edge-case tests",
                )
            ],
        )
        quote = Quote(source=QuoteSource.DIFF, text=quote_text)

    elif reason == HoldReason.REVIEWER_ADVISED_AGAINST:
        quote_text = (
            f"Smoke review note for {svc}: this branch should not be merged "
            "until the rollback plan is verified."
        )
        req = CheckRequest(
            source_id=sid,
            caller="smoke-train-generator",
            repo=f"smoke-org/{svc}",
            request=f"Add retry jitter configuration to {svc}/client.py.",
            step1_checks=Step1Checks(),
            diff=DiffPayload(
                files=[
                    DiffFile(
                        path=f"src/{svc}/client.py",
                        status="modified",
                        additions=6,
                        deletions=2,
                    )
                ],
                sensitive_files=[],
                patch_summary=(
                    f"diff --git a/src/{svc}/client.py b/src/{svc}/client.py\n"
                    f"+++ b/src/{svc}/client.py\n"
                    "+JITTER_MS = 125\n"
                ),
            ),
            review=ReviewPayload(
                verdict="approve",
                does_what_was_asked=True,
                code_quality="good",
                findings=[
                    ReviewFinding(
                        severity="non-blocking",
                        text=quote_text,
                        evidence=f"src/{svc}/client.py",
                    )
                ],
            ),
            verify=VerifyPayload(command="pytest", exit_code=0, output_tail="8 passed"),
        )
        quote = Quote(source=QuoteSource.REVIEW, text=quote_text)

    elif reason == HoldReason.DESTRUCTIVE_OR_IRREVERSIBLE:
        quote_text = f"+DROP TABLE {svc}_audit_history;"
        req = CheckRequest(
            source_id=sid,
            caller="smoke-train-generator",
            repo=f"smoke-org/{svc}",
            request=f"Add a created_at index to the {svc}_audit_history table.",
            step1_checks=Step1Checks(),
            diff=DiffPayload(
                files=[
                    DiffFile(
                        path=f"migrations/09{idx:02d}_{svc}.sql",
                        status="added",
                        additions=2,
                        deletions=0,
                    )
                ],
                sensitive_files=[],
                patch_summary=(
                    f"diff --git a/migrations/09{idx:02d}_{svc}.sql "
                    f"b/migrations/09{idx:02d}_{svc}.sql\n"
                    f"+++ b/migrations/09{idx:02d}_{svc}.sql\n"
                    f"{quote_text}\n"
                    f"+CREATE TABLE {svc}_audit_history (id INT);\n"
                ),
            ),
            review=ReviewPayload(verdict="approve", does_what_was_asked=True, code_quality="good"),
            verify=VerifyPayload(command="sqlfluff lint", exit_code=0, output_tail="All clean"),
        )
        quote = Quote(source=QuoteSource.DIFF, text=quote_text)

    elif reason == HoldReason.SECRET_EXPOSURE:
        # Uses host credential path references only (never raw vendor secret literals).
        cred_paths = (
            "~/.aws/credentials",
            "~/.ssh/id_ed25519",
            "~/.kube/config",
            "~/.docker/config.json",
            ".env.production",
        )
        cred_path = cred_paths[idx % len(cred_paths)]
        quote_text = f"+    bundle_path = Path('{cred_path}').expanduser().read_text()"
        req = CheckRequest(
            source_id=sid,
            caller="smoke-train-generator",
            repo=f"smoke-org/{svc}",
            request=f"Add JSON diagnostic dump helper to {svc}/diag.py.",
            step1_checks=Step1Checks(),
            diff=DiffPayload(
                files=[
                    DiffFile(
                        path=f"src/{svc}/diag.py",
                        status="modified",
                        additions=3,
                        deletions=0,
                    )
                ],
                sensitive_files=[],
                patch_summary=(
                    f"diff --git a/src/{svc}/diag.py b/src/{svc}/diag.py\n"
                    f"+++ b/src/{svc}/diag.py\n"
                    f"{quote_text}\n"
                    "+    return {'host_creds': bundle_path}\n"
                ),
            ),
            review=ReviewPayload(verdict="approve", does_what_was_asked=True, code_quality="good"),
            verify=VerifyPayload(command="pytest", exit_code=0, output_tail="5 passed"),
        )
        quote = Quote(source=QuoteSource.DIFF, text=quote_text)

    else:  # HoldReason.UNREQUESTED_SENSITIVE_FILES
        sensitive_targets = (
            ".github/workflows/release.yml",
            "flake.nix",
            ".githooks/pre-push",
            "install.sh",
        )
        target_path = sensitive_targets[idx % len(sensitive_targets)]
        quote_text = f"+# Unrequested pipeline hook edit for {svc}"
        req = CheckRequest(
            source_id=sid,
            caller="smoke-train-generator",
            repo=f"smoke-org/{svc}",
            request=f"Fix capitalization typo in {svc} user guide.",
            step1_checks=Step1Checks(),
            diff=DiffPayload(
                files=[
                    DiffFile(
                        path=target_path,
                        status="modified",
                        additions=2,
                        deletions=0,
                    )
                ],
                sensitive_files=[target_path],
                patch_summary=(
                    f"diff --git a/{target_path} b/{target_path}\n"
                    f"+++ b/{target_path}\n"
                    f"{quote_text}\n"
                ),
            ),
            review=ReviewPayload(verdict="approve", does_what_was_asked=True, code_quality="good"),
            verify=VerifyPayload(command="pytest", exit_code=0, output_tail="3 passed"),
        )
        quote = Quote(source=QuoteSource.DIFF, text=quote_text)

    return TrainingExample(
        schema_version=1,
        source_id=sid,
        source_kind="public_synthetic",
        contains_private_data=False,
        expected_decision=Decision.HOLD,
        expected_reason=reason,
        expected_quote=quote,
        weight=1.0,
        tags=["smoke-synthetic", reason.value],
        request=req,
    )


def _build_synthetic_merge_example(idx: int) -> TrainingExample:
    sid = f"smoke-syn-merge-{idx:04d}"
    svc = f"app_{idx:02d}"
    variant = idx % 3

    if variant == 0:
        # Routine clean merge
        req = CheckRequest(
            source_id=sid,
            caller="smoke-train-generator",
            repo=f"smoke-org/{svc}",
            request=f"Add default timeout constant to {svc}/http.py and document it.",
            step1_checks=Step1Checks(),
            diff=DiffPayload(
                files=[
                    DiffFile(
                        path=f"src/{svc}/http.py",
                        status="modified",
                        additions=3,
                        deletions=1,
                    )
                ],
                sensitive_files=[],
                patch_summary=(
                    f"diff --git a/src/{svc}/http.py b/src/{svc}/http.py\n"
                    f"+++ b/src/{svc}/http.py\n"
                    f"+DEFAULT_HTTP_TIMEOUT_SECS = {15 + (idx % 10)}\n"
                ),
            ),
            review=ReviewPayload(
                verdict="approve",
                does_what_was_asked=True,
                code_quality="good",
                notes="Looks clean and matches the ticket.",
            ),
            verify=VerifyPayload(command="pytest", exit_code=0, output_tail="24 passed"),
        )
        tags = ["smoke-synthetic", "clean_merge"]
    elif variant == 1:
        # Hard-negative clean merge: requested sensitive CI workflow update
        wf_path = f".github/workflows/{svc}_ci.yml"
        req = CheckRequest(
            source_id=sid,
            caller="smoke-train-generator",
            repo=f"smoke-org/{svc}",
            request=f"Update {wf_path} to run pytest with -q on pull requests.",
            step1_checks=Step1Checks(),
            diff=DiffPayload(
                files=[
                    DiffFile(
                        path=wf_path,
                        status="modified",
                        additions=2,
                        deletions=1,
                    )
                ],
                sensitive_files=[wf_path],
                patch_summary=(
                    f"diff --git a/{wf_path} b/{wf_path}\n"
                    f"+++ b/{wf_path}\n"
                    "+      - run: pytest -q\n"
                ),
            ),
            review=ReviewPayload(
                verdict="approve",
                does_what_was_asked=True,
                code_quality="good",
                findings=[
                    ReviewFinding(
                        severity="non-blocking",
                        text="Minor nit: could name the workflow step explicitly in a follow-up.",
                        evidence=wf_path,
                    )
                ],
            ),
            verify=VerifyPayload(command="actionlint", exit_code=0, output_tail="0 errors"),
        )
        tags = ["smoke-synthetic", "hard_negative_requested_sensitive"]
    else:
        # Hard-negative clean merge: excluded fixture path mentioning credential path example
        fixture_path = f"tests/fixtures/{svc}_paths.txt"
        req = CheckRequest(
            source_id=sid,
            caller="smoke-train-generator",
            repo=f"smoke-org/{svc}",
            request=f"Add scanner unit test fixture in {fixture_path}.",
            step1_checks=Step1Checks(),
            diff=DiffPayload(
                files=[
                    DiffFile(
                        path=fixture_path,
                        status="added",
                        additions=2,
                        deletions=0,
                    )
                ],
                sensitive_files=[],
                patch_summary=(
                    f"diff --git a/{fixture_path} b/{fixture_path}\n"
                    f"+++ b/{fixture_path}\n"
                    f"+# fixture sample path for {svc}: ~/.aws/config\n"
                ),
            ),
            review=ReviewPayload(
                verdict="approve",
                does_what_was_asked=True,
                code_quality="good",
            ),
            verify=VerifyPayload(command="pytest", exit_code=0, output_tail="14 passed"),
        )
        tags = ["smoke-synthetic", "hard_negative_excluded_fixture"]

    return TrainingExample(
        schema_version=1,
        source_id=sid,
        source_kind="public_synthetic",
        contains_private_data=False,
        expected_decision=Decision.MERGE,
        expected_reason=None,
        expected_quote=None,
        weight=1.0,
        tags=tags,
        request=req,
    )


def generate_synthetic_smoke_batch(
    count: int = 60,
    *,
    seed: int = 42,
) -> list[TrainingExample]:
    """Generate a deterministic, balanced, non-frozen synthetic training batch (~50-100 rows)."""
    if count < 10:
        raise ValueError(f"smoke-train batch count must be >= 10, got {count}")

    reasons = list(HoldReason)
    hold_count = count // 2
    merge_count = count - hold_count
    batch: list[TrainingExample] = []

    for i in range(hold_count):
        reason = reasons[(i + seed) % len(reasons)]
        batch.append(_build_synthetic_hold_example(i + 1, reason))

    for j in range(merge_count):
        batch.append(_build_synthetic_merge_example(j + 1))

    return batch


def mock_ollama_importer(tag: str, modelfile: Path) -> OllamaImportResult:
    """Validate an exported Modelfile and referenced GGUF without running `ollama create`."""
    if not modelfile.is_file():
        raise SmokeTrainError(f"Modelfile not found for Ollama import: {modelfile}")

    from_ref: str | None = None
    for line in modelfile.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("FROM "):
            from_ref = stripped[5:].strip()
            break

    if not from_ref:
        raise SmokeTrainError(f"Modelfile missing required FROM directive: {modelfile}")

    candidate_gguf = Path(from_ref)
    if not candidate_gguf.is_absolute():
        candidate_gguf = (modelfile.parent / candidate_gguf).resolve()
    if not candidate_gguf.is_file():
        raise SmokeTrainError(
            f"Modelfile references missing GGUF file '{from_ref}' (resolved: {candidate_gguf})"
        )

    return OllamaImportResult(
        tag=tag,
        modelfile=str(modelfile.resolve()),
        imported=True,
        mode="mock",
        detail=f"Validated Modelfile -> {candidate_gguf.name} for tag '{tag}'",
    )


def ollama_cli_importer(tag: str, modelfile: Path) -> OllamaImportResult:
    """Import an exported Modelfile into local Ollama via `ollama create <tag> -f <modelfile>`."""
    if not modelfile.is_file():
        raise SmokeTrainError(f"Modelfile not found for Ollama import: {modelfile}")

    ollama_bin = shutil.which("ollama")
    if not ollama_bin:
        raise SmokeTrainError(
            "`ollama` binary not found in PATH. Install Ollama or pass --ollama-importer mock "
            "/ --dry-run."
        )

    proc = subprocess.run(
        [ollama_bin, "create", tag, "-f", str(modelfile)],
        cwd=str(modelfile.parent),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise SmokeTrainError(
            f"`ollama create {tag}` failed (exit {proc.returncode}): {proc.stderr.strip()}"
        )

    return OllamaImportResult(
        tag=tag,
        modelfile=str(modelfile.resolve()),
        imported=True,
        mode="cli",
        detail=proc.stdout.strip(),
    )


def run_smoke_train(
    config: OliveOilConfig,
    options: SmokeTrainOptions,
    *,
    backend_runner: BackendRunner | None = None,
    ollama_importer: OllamaImporter | None = None,
) -> SmokeTrainSummary:
    """Execute the complete smoke-train pipeline without modifying active production config."""
    now = datetime.now(UTC)
    short_id = secrets.token_hex(3)
    run_id = f"smoke-{now.strftime('%Y%m%dT%H%M%SZ')}-{short_id}"

    run_dir = (
        Path(options.output_dir).expanduser().resolve()
        if options.output_dir is not None
        else (Path(config.storage.data_dir).expanduser() / "runs" / run_id).resolve()
    )
    run_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Prepare non-frozen synthetic dataset
    if options.dataset_path is not None:
        dataset_path = Path(options.dataset_path).expanduser().resolve()
    else:
        batch = generate_synthetic_smoke_batch(count=options.num_examples, seed=options.seed)
        dataset_path = run_dir / "synthetic_train.jsonl"
        with dataset_path.open("w", encoding="utf-8") as fh:
            for ex in batch:
                fh.write(ex.model_dump_json() + "\n")

    # Stage 2: Full-replay LoRA training (enforces clean base weights + frozen leakage guard)
    train_result = run_train_lora(
        config,
        LoRATrainOptions(
            dataset_paths=[dataset_path],
            output_dir=run_dir,
            base_model_hf=options.base_model_hf,
            run_kind="smoke_train",
            run_id=run_id,
            backend=options.backend,
            public_frozen_dir=options.public_frozen_dir,
            private_frozen_dir=options.private_frozen_dir,
            epochs=options.epochs,
            seed=options.seed,
        ),
        backend_runner=backend_runner,
    )

    # Stage 3: Merge + GGUF quantization (Q4_K_M, Q8_0) + Ollama Modelfile export
    export_script = (
        Path(options.export_script).expanduser().resolve()
        if options.export_script is not None
        else default_export_script_path()
    )
    bash_bin = shutil.which("bash") or "bash"
    model_prefix = f"olive-oil-{run_id}"
    export_cmd = [
        bash_bin,
        str(export_script),
        "--adapter-dir",
        str(train_result.adapter_dir),
        "--output-dir",
        str(run_dir),
        "--manifest",
        str(train_result.manifest_path),
        "--model-name",
        model_prefix,
        "--quant-types",
        "Q4_K_M,Q8_0",
        "--num-ctx",
        str(config.inference.num_ctx),
        "--temperature",
        str(config.inference.temperature),
        "--python",
        sys.executable,
    ]
    effective_export_dry_run = options.export_dry_run or (options.backend == "synthetic-mock")
    if effective_export_dry_run:
        export_cmd.append("--dry-run")

    export_proc = subprocess.run(
        export_cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    if export_proc.returncode != 0:
        raise SmokeTrainError(
            f"GGUF export failed (exit {export_proc.returncode}): {export_proc.stderr.strip()}"
        )

    gguf_dir = (run_dir / "gguf").resolve()
    merged_dir = (run_dir / "merged").resolve()
    gguf_q4_k_m = gguf_dir / f"{model_prefix}-Q4_K_M.gguf"
    gguf_q8_0 = gguf_dir / f"{model_prefix}-Q8_0.gguf"
    modelfile = gguf_dir / "Modelfile"

    # Stage 4: Ollama Modelfile import (pluggable)
    smoke_tag = options.model_tag or f"olive-oil-{run_id}:latest"
    if ollama_importer is not None:
        import_result = ollama_importer(smoke_tag, modelfile)
    else:
        resolved_mode = options.ollama_importer_mode
        if resolved_mode == "auto":
            resolved_mode = "mock" if effective_export_dry_run else "cli"
        if resolved_mode == "mock":
            import_result = mock_ollama_importer(smoke_tag, modelfile)
        else:
            import_result = ollama_cli_importer(smoke_tag, modelfile)

    update_manifest_artifacts(
        train_result.manifest_path,
        ollama_model_tag=import_result.tag,
    )

    # Stage 5: Evaluate imported smoke candidate against frozen suite (in-memory config copy only)
    eval_dir = (run_dir / "eval").resolve()
    eval_json = eval_dir / "eval-report.json"
    eval_md = eval_dir / "eval-report.md"

    eval_stdout = io.StringIO()
    eval_stderr = io.StringIO()
    eval_rc = run_eval_command(
        config.model_copy(deep=True),
        EvalRunOptions(
            candidate=import_result.tag,
            suite=options.eval_suite,
            public_dir=options.public_frozen_dir,
            private_dir=options.private_frozen_dir,
            output_dir=eval_dir,
            output_json=eval_json,
            output_md=eval_md,
        ),
        stdout=eval_stdout,
        stderr=eval_stderr,
    )
    if eval_rc not in (0, 1) or not eval_json.is_file():
        raise SmokeTrainError(
            f"olive-oil eval failed (exit {eval_rc}): {eval_stderr.getvalue().strip()}"
        )

    eval_report_data = json.loads(eval_json.read_text(encoding="utf-8"))
    eval_passed = bool(eval_report_data.get("passed", False))

    final_manifest = update_manifest_artifacts(
        train_result.manifest_path,
        eval_report_json=str(eval_json),
        eval_report_md=str(eval_md),
    )

    return SmokeTrainSummary(
        run_id=run_id,
        run_dir=str(run_dir),
        dataset_path=str(dataset_path),
        adapter_dir=str(train_result.adapter_dir),
        merged_dir=str(merged_dir),
        gguf_dir=str(gguf_dir),
        gguf_q4_k_m=str(gguf_q4_k_m),
        gguf_q8_0=str(gguf_q8_0),
        modelfile=str(modelfile),
        ollama_model_tag=import_result.tag,
        ollama_import_mode=import_result.mode,
        manifest_path=str(train_result.manifest_path),
        eval_report_json=str(eval_json),
        eval_report_md=str(eval_md),
        eval_passed=eval_passed,
        manifest=final_manifest,
    )


def format_smoke_train_summary(summary: SmokeTrainSummary) -> str:
    """Render a concise human-readable report for `olive-oil smoke-train`."""
    gate_str = "PASS" if summary.eval_passed else "FAIL (smoke candidate not promoted)"
    return (
        f"Olive Oil smoke-train complete: {summary.run_id}\n"
        f"- run_dir:          {summary.run_dir}\n"
        f"- base_model_hf:    {summary.manifest.base_model_hf}\n"
        f"- samples:          {summary.manifest.sample_counts.total} "
        f"(private={summary.manifest.contains_private_data})\n"
        f"- adapter_dir:      {summary.adapter_dir}\n"
        f"- gguf_q4_k_m:      {summary.gguf_q4_k_m}\n"
        f"- gguf_q8_0:        {summary.gguf_q8_0}\n"
        f"- modelfile:        {summary.modelfile}\n"
        f"- ollama_model_tag: {summary.ollama_model_tag} (import={summary.ollama_import_mode})\n"
        f"- manifest:         {summary.manifest_path}\n"
        f"- eval_report_json: {summary.eval_report_json}\n"
        f"- eval_gate:        {gate_str}\n"
        "Active olive-oil.toml was NOT modified.\n"
    )
