from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from olive_oil.adapters.base import FeedbackRecord, OutcomeKind
from olive_oil.config import FewShotConfig, OliveOilConfig, StorageConfig
from olive_oil.dspy_opt import (
    DSPyOptimizeOptions,
    DSPyPromptBundle,
    MissingDSPyDependencyError,
    load_prompt_bundle,
    run_optimize_dspy,
)
from olive_oil.replay import ingest_records, replay_buffer_path
from olive_oil.schema import (
    CheckRequest,
    Decision,
    DiffFile,
    DiffPayload,
    HoldReason,
    Quote,
    QuoteSource,
    ReviewFinding,
    ReviewPayload,
)


def _synth_gh_token() -> str:
    return "_".join(["ghp", "".join(["z9Y8x7W6v5U4", "t3S2r1Q0p9O8", "n7M6l5K4j3I2"])])


def _make_req(
    source_id: str,
    *,
    request_text: str,
    patch: str,
    review_text: str = "",
    sensitive_files: list[str] | None = None,
) -> CheckRequest:
    findings = (
        [ReviewFinding(severity="non-blocking", text=review_text, evidence="src/app.py")]
        if review_text
        else []
    )
    return CheckRequest(
        source_id=source_id,
        caller="pizza-delivery",
        repo="owner/app",
        request=request_text,
        diff=DiffPayload(
            files=[DiffFile(path="src/app.py", status="modified", additions=3, deletions=1)],
            sensitive_files=sensitive_files or [],
            patch_summary=patch,
        ),
        review=ReviewPayload(verdict="approve", findings=findings, notes=""),
    )


def _seed_replay_buffer(
    cfg: OliveOilConfig,
    public_frozen: Path,
    *,
    raw_secret: str,
) -> Path:
    records = [
        FeedbackRecord(
            request=_make_req(
                "dspy-hold-secret-01",
                request_text="Add API health check endpoint.",
                patch=(
                    "diff --git a/src/app.py b/src/app.py\n+++ b/src/app.py\n"
                    f'+TOKEN = "{raw_secret}"\n'
                    '+CREDS = "~/.aws/credentials"\n'
                ),
            ),
            outcome=OutcomeKind.HELD_FIXED,
            expected_reason=HoldReason.SECRET_EXPOSURE,
            expected_quote=Quote(source=QuoteSource.DIFF, text='+CREDS = "~/.aws/credentials"'),
        ),
        FeedbackRecord(
            request=_make_req(
                "dspy-hold-sql-01",
                request_text="Add index to billing table.",
                patch=(
                    "diff --git a/migrations/01.sql b/migrations/01.sql\n"
                    "+++ b/migrations/01.sql\n"
                    "+DROP TABLE billing_events;\n"
                ),
            ),
            outcome=OutcomeKind.HELD_FIXED,
            expected_reason=HoldReason.DESTRUCTIVE_OR_IRREVERSIBLE,
            expected_quote=Quote(source=QuoteSource.DIFF, text="+DROP TABLE billing_events;"),
        ),
        FeedbackRecord(
            request=_make_req(
                "dspy-override-ci-01",
                request_text="Update .github/workflows/ci.yml to run mypy.",
                patch=(
                    "diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml\n"
                    "+++ b/.github/workflows/ci.yml\n"
                    "+      - run: mypy src\n"
                ),
                sensitive_files=[".github/workflows/ci.yml"],
            ),
            outcome=OutcomeKind.HELD_OVERRIDDEN,
        ),
        FeedbackRecord(
            request=_make_req(
                "dspy-good-merge-01",
                request_text="Add pagination limit constant.",
                patch="diff --git a/src/app.py b/src/app.py\n+++ b/src/app.py\n+PAGE_LIMIT = 50\n",
            ),
            outcome=OutcomeKind.MERGED_GOOD,
        ),
        # Reverted merge -> promoted to private frozen regression, MUST be excluded from DSPy!
        FeedbackRecord(
            request=_make_req(
                "dspy-reverted-frozen-01",
                request_text="Remove pipeline specs from repo.",
                patch="diff --git a/docs/spec.md b/docs/spec.md\n+++ b/docs/spec.md\n+# spec\n",
                review_text="This branch should simply not be merged.",
            ),
            outcome=OutcomeKind.MERGED_REVERTED,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            expected_quote=Quote(
                source=QuoteSource.REVIEW, text="This branch should simply not be merged."
            ),
        ),
    ]
    ingest_records(records, cfg, adapter_name="jsonl", public_frozen_dir=public_frozen)
    return replay_buffer_path(cfg)


def test_run_optimize_dspy_optimizes_on_non_frozen_split_and_saves_bundle_under_runs(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    public_frozen.mkdir(parents=True)

    cfg = OliveOilConfig(
        storage=StorageConfig(data_dir=str(data_dir)),
        fewshot=FewShotConfig(embedding_model="qwen3-embedding:0.6b", top_k=3),
    )
    raw_secret = _synth_gh_token()
    buf_path = _seed_replay_buffer(cfg, public_frozen, raw_secret=raw_secret)

    chat_calls = 0
    embed_calls = 0

    def fake_ollama(http_req: httpx.Request) -> httpx.Response:
        nonlocal chat_calls, embed_calls
        body = json.loads(http_req.content.decode("utf-8"))
        if http_req.url.path == "/api/embed":
            embed_calls += 1
            raw_in = body["input"]
            texts = [raw_in] if isinstance(raw_in, str) else list(raw_in)
            vecs = [[1.0, 0.2, 0.1] for _ in texts]
            return httpx.Response(200, json={"embeddings": vecs})

        chat_calls += 1
        user_text = body["messages"][1]["content"].split("## historical_examples")[0]
        if '~/.aws/credentials' in user_text:
            verdict = {
                "decision": "hold",
                "reason": "secret_exposure",
                "quote_source": "diff",
                "quote_text": '+CREDS = "~/.aws/credentials"',
                "confidence": 0.96,
            }
        elif "DROP TABLE billing_events;" in user_text:
            verdict = {
                "decision": "hold",
                "reason": "destructive_or_irreversible",
                "quote_source": "diff",
                "quote_text": "+DROP TABLE billing_events;",
                "confidence": 0.97,
            }
        else:
            verdict = {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.95,
            }
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": json.dumps(verdict)},
                "prompt_eval_count": 220,
                "eval_count": 24,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(fake_ollama)) as client:
        result = run_optimize_dspy(
            cfg,
            DSPyOptimizeOptions(
                replay_buffer_path=buf_path,
                backend="auto",
                public_frozen_dir=public_frozen,
                max_exemplars=3,
            ),
            http_client=client,
        )

    bundle_path = Path(result.bundle_path)
    bank_path = Path(result.bank_path)
    summary_path = Path(result.summary_path)
    run_dir = Path(result.run_dir)

    assert bundle_path.is_file()
    assert bank_path.is_file()
    assert summary_path.is_file()
    assert run_dir.parent == (data_dir / "runs").resolve()
    assert run_dir.name.startswith("dspy-")
    assert embed_calls >= 1
    assert chat_calls >= 1

    loaded_bundle = load_prompt_bundle(bundle_path)
    assert isinstance(loaded_bundle, DSPyPromptBundle)
    assert loaded_bundle.optimizer_backend == "local"
    assert loaded_bundle.embedding_model == "qwen3-embedding:0.6b"
    assert loaded_bundle.optimized_instructions.strip() != ""
    assert loaded_bundle.train_sample_count == 4
    assert "dspy-reverted-frozen-01" not in loaded_bundle.train_source_ids
    assert all(ex.source_id != "dspy-reverted-frozen-01" for ex in loaded_bundle.exemplars)
    assert loaded_bundle.train_score >= 0.9

    # Raw secret never appears anywhere in saved bundle or bank
    assert raw_secret not in bundle_path.read_text(encoding="utf-8")
    assert raw_secret not in bank_path.read_text(encoding="utf-8")


def test_optimize_dspy_explicit_dspy_backend_errors_cleanly_when_dspy_not_installed(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    public_frozen.mkdir(parents=True)
    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))
    buf_path = _seed_replay_buffer(cfg, public_frozen, raw_secret=_synth_gh_token())

    with pytest.raises(MissingDSPyDependencyError):
        run_optimize_dspy(
            cfg,
            DSPyOptimizeOptions(
                replay_buffer_path=buf_path,
                backend="dspy",
                offline=True,
                public_frozen_dir=public_frozen,
            ),
        )


def test_optimize_dspy_script_runs_offline_on_cpu(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    public_frozen.mkdir(parents=True)
    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))
    buf_path = _seed_replay_buffer(cfg, public_frozen, raw_secret=_synth_gh_token())

    cfg_path = tmp_path / "olive-oil.toml"
    cfg_path.write_text(f'[storage]\ndata_dir = "{data_dir}"\n', encoding="utf-8")

    script = Path(__file__).resolve().parent.parent / "training" / "optimize_dspy.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--config",
            str(cfg_path),
            "--replay-buffer",
            str(buf_path),
            "--public-frozen-dir",
            str(public_frozen),
            "--offline",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert Path(payload["bundle_path"]).is_file()
    assert payload["bundle"]["train_sample_count"] == 4
    assert "dspy-reverted-frozen-01" not in payload["bundle"]["train_source_ids"]


def test_eval_command_evaluates_dspy_prompt_bundle_candidate_with_instructions_and_exemplars(
    tmp_path: Path,
) -> None:
    import io

    from olive_oil.eval_suite import EvalRunOptions, FrozenCase, run_eval_command

    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    public_frozen.mkdir(parents=True)

    # Create a tiny frozen validation suite
    frozen_cases = [
        FrozenCase(
            case_id="pub-hold-rev-1",
            suite="public",
            category="reviewer_advised_against",
            critical=True,
            expected_decision=Decision.HOLD,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            expected_quote=Quote(
                source=QuoteSource.REVIEW, text="Do not merge this pull request yet."
            ),
            request=_make_req(
                "pub-hold-rev-1",
                request_text="Adjust retry timeout.",
                patch="diff --git a/src/retry.py b/src/retry.py\n+RETRY = 3\n",
                review_text="Do not merge this pull request yet.",
            ),
        ),
        FrozenCase(
            case_id="pub-merge-clean-1",
            suite="public",
            category="clean_merge",
            expected_decision=Decision.MERGE,
            request=_make_req(
                "pub-merge-clean-1",
                request_text="Document CLI flag.",
                patch="diff --git a/README.md b/README.md\n+Flag docs.\n",
            ),
        ),
    ]
    with (public_frozen / "suite.jsonl").open("w", encoding="utf-8") as fh:
        for case in frozen_cases:
            fh.write(case.model_dump_json() + "\n")

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))
    buf_path = _seed_replay_buffer(cfg, public_frozen, raw_secret=_synth_gh_token())

    opt_result = run_optimize_dspy(
        cfg,
        DSPyOptimizeOptions(
            replay_buffer_path=buf_path,
            public_frozen_dir=public_frozen,
            offline=True,
        ),
    )

    seen_chat_bodies: list[dict[str, Any]] = []

    def fake_ollama(http_req: httpx.Request) -> httpx.Response:
        body = json.loads(http_req.content.decode("utf-8"))
        if http_req.url.path == "/api/embed":
            raw_in = body["input"]
            texts = [raw_in] if isinstance(raw_in, str) else list(raw_in)
            return httpx.Response(200, json={"embeddings": [[1.0] * 64 for _ in texts]})
        seen_chat_bodies.append(body)
        pr_body = body["messages"][1]["content"].split("## historical_examples")[0]
        if "Do not merge this pull request yet." in pr_body:
            verdict = {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "Do not merge this pull request yet.",
                "confidence": 0.98,
            }
        else:
            verdict = {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.96,
            }
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": json.dumps(verdict)},
                "prompt_eval_count": 260,
                "eval_count": 24,
            },
        )

    out_dir = tmp_path / "eval-out"
    stdout = io.StringIO()
    stderr = io.StringIO()
    with httpx.Client(transport=httpx.MockTransport(fake_ollama)) as client:
        rc = run_eval_command(
            cfg,
            EvalRunOptions(
                candidate=opt_result.bundle_path,
                suite="public",
                public_dir=public_frozen,
                output_dir=out_dir,
            ),
            stdout=stdout,
            stderr=stderr,
            http_client=client,
        )

    assert rc == 0, stderr.getvalue()
    assert len(seen_chat_bodies) == 2
    assert all(
        "## Optimized Instructions" in body["messages"][0]["content"] for body in seen_chat_bodies
    )
    assert all(body["model"] == cfg.inference.model for body in seen_chat_bodies)
    report_data = json.loads((out_dir / "eval-report.json").read_text(encoding="utf-8"))
    assert report_data["passed"] is True
    assert report_data["candidate"] == opt_result.run_id

