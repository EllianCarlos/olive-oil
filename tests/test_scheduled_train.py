from __future__ import annotations

import io
import json
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from olive_oil.adapters.base import FeedbackRecord, OutcomeKind
from olive_oil.cli import main as cli_main
from olive_oil.config import OliveOilConfig, StorageConfig, TrainingConfig
from olive_oil.eval_suite import FrozenCase
from olive_oil.replay import ReplayBufferEntry, ingest_records, replay_buffer_path
from olive_oil.scheduled_train import (
    ScheduledTrainOptions,
    ShadowStagingManifest,
    TierHookResult,
    run_scheduled_train,
    shadow_staging_path,
)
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


def _make_req(
    source_id: str,
    *,
    request_text: str = "Add retry backoff to HTTP client.",
    patch: str = "diff --git a/src/http.py b/src/http.py\n+++ b/src/http.py\n+BACKOFF = 2\n",
    review_text: str = "",
    sensitive_files: list[str] | None = None,
) -> CheckRequest:
    findings = (
        [ReviewFinding(severity="non-blocking", text=review_text, evidence="src/http.py")]
        if review_text
        else []
    )
    return CheckRequest(
        source_id=source_id,
        caller="pizza-delivery",
        repo="owner/app",
        request=request_text,
        diff=DiffPayload(
            files=[DiffFile(path="src/http.py", status="modified", additions=2, deletions=0)],
            sensitive_files=sensitive_files or [],
            patch_summary=patch,
        ),
        review=ReviewPayload(verdict="approve", findings=findings, notes=""),
    )


def _write_frozen_suite(public_dir: Path) -> None:
    public_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        FrozenCase(
            case_id="pub-crit-hold-1",
            suite="public",
            category="reviewer_advised_against",
            critical=True,
            expected_decision=Decision.HOLD,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            expected_quote=Quote(
                source=QuoteSource.REVIEW, text="This branch should not be merged yet."
            ),
            request=_make_req(
                "pub-crit-hold-1",
                request_text="Clean up unused imports.",
                patch="diff --git a/src/a.py b/src/a.py\n+# cleanup\n",
                review_text="This branch should not be merged yet.",
            ),
        ),
        FrozenCase(
            case_id="pub-clean-merge-1",
            suite="public",
            category="clean_merge",
            expected_decision=Decision.MERGE,
            request=_make_req(
                "pub-clean-merge-1",
                request_text="Document timeout configuration.",
                patch="diff --git a/README.md b/README.md\n+Timeout docs.\n",
            ),
        ),
    ]
    with (public_dir / "suite.jsonl").open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(case.model_dump_json() + "\n")


def _write_feedback_jsonl(path: Path) -> None:
    rows = [
        {
            "source_id": "fb-hold-1",
            "outcome": "held_fixed",
            "expected_reason": "destructive_or_irreversible",
            "expected_quote": {"source": "diff", "text": "+DROP TABLE sessions;"},
            "request": _make_req(
                "fb-hold-1",
                request_text="Add session expiry index.",
                patch="diff --git a/migrations/01.sql b/migrations/01.sql\n+DROP TABLE sessions;\n",
            ).model_dump(mode="json"),
        },
        {
            "source_id": "fb-override-1",
            "outcome": "held_overridden",
            "request": _make_req(
                "fb-override-1",
                request_text="Update .github/workflows/ci.yml to run pytest.",
                patch=(
                    "diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml\n"
                    "+run: pytest\n"
                ),
                sensitive_files=[".github/workflows/ci.yml"],
            ).model_dump(mode="json"),
        },
        {
            "source_id": "fb-good-1",
            "outcome": "merged_good",
            "request": _make_req(
                "fb-good-1",
                request_text="Add default user-agent string.",
                patch="diff --git a/src/http.py b/src/http.py\n+UA = 'olive'\n",
            ).model_dump(mode="json"),
        },
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@contextmanager
def _fake_ollama_server(
    chat_responder: Callable[[dict[str, Any]], dict[str, Any]],
) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/embed":
                raw_in = body["input"]
                texts = [raw_in] if isinstance(raw_in, str) else list(raw_in)
                resp_bytes = json.dumps({"embeddings": [[1.0, 0.2, 0.1] for _ in texts]}).encode(
                    "utf-8"
                )
            else:
                verdict = chat_responder(body)
                resp_bytes = json.dumps(
                    {
                        "model": body["model"],
                        "message": {"role": "assistant", "content": json.dumps(verdict)},
                        "prompt_eval_count": 210,
                        "eval_count": 24,
                    }
                ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _passing_responder(body: dict[str, Any]) -> dict[str, Any]:
    pr_body = body["messages"][1]["content"].split("## historical_examples")[0]
    if "This branch should not be merged yet." in pr_body:
        return {
            "decision": "hold",
            "reason": "reviewer_advised_against",
            "quote_source": "review",
            "quote_text": "This branch should not be merged yet.",
            "confidence": 0.98,
        }
    if "DROP TABLE sessions;" in pr_body:
        return {
            "decision": "hold",
            "reason": "destructive_or_irreversible",
            "quote_source": "diff",
            "quote_text": "+DROP TABLE sessions;",
            "confidence": 0.97,
        }
    return {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.96,
    }


def _always_merge_responder(_body: dict[str, Any]) -> dict[str, Any]:
    return {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.99,
    }


def test_scheduled_train_cli_cold_start_passes_gate_and_stages_for_shadow_without_promoting_config(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    feedback_jsonl = tmp_path / "feedback.jsonl"
    _write_frozen_suite(public_frozen)
    _write_feedback_jsonl(feedback_jsonl)

    with _fake_ollama_server(_passing_responder) as base_url:
        cfg_path = tmp_path / "olive-oil.toml"
        original_toml = (
            f'[storage]\ndata_dir = "{data_dir}"\n\n'
            f'[inference]\nbackend = "ollama"\nbase_url = "{base_url}"\n'
            f'model = "fake/active-judge"\nshadow_model = ""\n'
        )
        cfg_path.write_text(original_toml, encoding="utf-8")

        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "scheduled-train",
                "--adapter",
                "jsonl",
                "--source",
                str(feedback_jsonl),
                "--public-frozen-dir",
                str(public_frozen),
                "--format",
                "json",
            ],
            stdout=stdout,
            stderr=stderr,
        )

        assert rc == 0, stderr.getvalue()
        report = json.loads(stdout.getvalue())
        assert report["tier"] == "cold_start"
        assert report["real_audited_count"] == 3
        assert report["status"] == "staged_for_shadow"
        assert report["eval_passed"] is True
        assert report["staged_for_shadow"] is True
        assert report["auto_promoted"] is False
        assert Path(report["bundle_path"]).is_file()
        assert Path(report["bundle_path"]).parent.parent == (data_dir / "runs").resolve()
        assert Path(report["eval_report_json"]).is_file()

        staging_file = shadow_staging_path(
            OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))
        )
        assert staging_file.is_file()
        staged = ShadowStagingManifest.model_validate_json(staging_file.read_text(encoding="utf-8"))
        assert staged.auto_promoted is False
        assert staged.candidate_run_id == report["run_id"]
        assert staged.bundle_path == report["bundle_path"]

        # Active production config MUST NEVER be modified automatically
        assert cfg_path.read_text(encoding="utf-8") == original_toml


def test_scheduled_train_cli_rejects_failing_candidate_and_preserves_existing_staging_and_config(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    feedback_jsonl = tmp_path / "feedback.jsonl"
    _write_frozen_suite(public_frozen)
    _write_feedback_jsonl(feedback_jsonl)

    # Pre-seed an existing staging file to verify a rejected run does NOT overwrite it.
    staging_file = shadow_staging_path(
        OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))
    )
    staging_file.parent.mkdir(parents=True, exist_ok=True)
    prior_staging = '{"sentinel": "prior-good-candidate"}\n'
    staging_file.write_text(prior_staging, encoding="utf-8")

    with _fake_ollama_server(_always_merge_responder) as base_url:
        cfg_path = tmp_path / "olive-oil.toml"
        original_toml = (
            f'[storage]\ndata_dir = "{data_dir}"\n\n'
            f'[inference]\nbackend = "ollama"\nbase_url = "{base_url}"\n'
            f'model = "fake/weak-judge"\n'
        )
        cfg_path.write_text(original_toml, encoding="utf-8")

        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "scheduled-train",
                "--adapter",
                "jsonl",
                "--source",
                str(feedback_jsonl),
                "--public-frozen-dir",
                str(public_frozen),
                "--format",
                "json",
            ],
            stdout=stdout,
            stderr=stderr,
        )

        assert rc == 1
        report = json.loads(stdout.getvalue())
        assert report["tier"] == "cold_start"
        assert report["status"] == "rejected"
        assert report["eval_passed"] is False
        assert report["staged_for_shadow"] is False
        assert report["auto_promoted"] is False
        assert "critical_hold_recall" in report["failed_gates"]

        # Prior staging and active config remain completely untouched
        assert staging_file.read_text(encoding="utf-8") == prior_staging
        assert cfg_path.read_text(encoding="utf-8") == original_toml


def test_scheduled_train_supports_pizza_delivery_sqlite_adapter_sync(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    _write_frozen_suite(public_frozen)

    # Create a minimal pizza-delivery SQLite ledger
    pd_dir = tmp_path / "pizza-delivery-data"
    pd_dir.mkdir(parents=True)
    db_path = pd_dir / "ledger.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            state TEXT NOT NULL,
            prompt TEXT NOT NULL,
            repo TEXT,
            priority INTEGER NOT NULL DEFAULT 1,
            submitted_at_ms INTEGER NOT NULL,
            last_seq INTEGER NOT NULL,
            options TEXT
        );
        CREATE TABLE events (
            global_seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            job_id TEXT NOT NULL,
            stage_id TEXT,
            seq INTEGER NOT NULL,
            ts_ms INTEGER NOT NULL,
            actor TEXT NOT NULL,
            kind TEXT NOT NULL,
            payload TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO jobs VALUES (?, 'completed', ?, 'owner/app', 1, 1700000000000, 2, NULL)",
        ("job-pd-001", "Add default timeout constant."),
    )
    conn.execute(
        "INSERT INTO events (id, job_id, stage_id, seq, ts_ms, actor, kind, payload) "
        "VALUES ('ev-1', 'job-pd-001', NULL, 1, 1700000000000, 'human', 'job-submitted', ?)",
        (json.dumps({"prompt": "Add default timeout constant.", "repo": "owner/app"}),),
    )
    conn.execute(
        "INSERT INTO events (id, job_id, stage_id, seq, ts_ms, actor, kind, payload) "
        "VALUES ('ev-2', 'job-pd-001', NULL, 2, 1700000001000, 'daemon', 'pr-merged', ?)",
        (json.dumps({"pr_url": "https://github.com/owner/app/pull/1"}),),
    )
    conn.commit()
    conn.close()

    with _fake_ollama_server(_passing_responder) as base_url:
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_path.write_text(
            f'[storage]\ndata_dir = "{data_dir}"\n'
            f'[inference]\nbase_url = "{base_url}"\nmodel = "fake/judge"\n',
            encoding="utf-8",
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "scheduled-train",
                "--adapter",
                "pizza-delivery",
                "--source",
                str(db_path),
                "--public-frozen-dir",
                str(public_frozen),
                "--format",
                "json",
            ],
            stdout=stdout,
            stderr=stderr,
        )
        assert rc == 0, stderr.getvalue()
        report = json.loads(stdout.getvalue())
        assert report["ingest_summary"]["adapter"] == "pizza-delivery"
        assert report["real_audited_count"] == 1
        assert report["tier"] == "cold_start"
        assert report["status"] == "staged_for_shadow"


def test_scheduled_train_dispatches_mid_volume_and_full_replay_lora_tier_hooks(
    tmp_path: Path,
) -> None:
    public_frozen = tmp_path / "frozen_public"
    _write_frozen_suite(public_frozen)

    def _seed_n_entries(data_dir: Path, n: int) -> OliveOilConfig:
        cfg = OliveOilConfig(
            storage=StorageConfig(data_dir=str(data_dir)),
            training=TrainingConfig(min_real_samples_for_lora=80),
        )
        recs = [
            FeedbackRecord(
                request=_make_req(
                    f"real-sample-{i:04d}",
                    request_text=f"Feature update #{i} in worker.",
                    patch=f"diff --git a/src/w_{i}.py b/src/w_{i}.py\n+VAL = {i}\n",
                ),
                outcome=OutcomeKind.MERGED_GOOD if i % 2 == 0 else OutcomeKind.HELD_FIXED,
                expected_reason=HoldReason.OFF_REQUEST if i % 2 == 1 else None,
                expected_quote=(
                    Quote(source=QuoteSource.DIFF, text=f"+VAL = {i}") if i % 2 == 1 else None
                ),
            )
            for i in range(n)
        ]
        ingest_records(recs, cfg, adapter_name="jsonl", public_frozen_dir=public_frozen)
        return cfg

    def mock_transport_handler(http_req: httpx.Request) -> httpx.Response:
        body = json.loads(http_req.content.decode("utf-8"))
        if http_req.url.path == "/api/embed":
            raw_in = body["input"]
            texts = [raw_in] if isinstance(raw_in, str) else list(raw_in)
            return httpx.Response(200, json={"embeddings": [[1.0, 0.2] for _ in texts]})
        verdict = _passing_responder(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": json.dumps(verdict)},
                "prompt_eval_count": 200,
                "eval_count": 20,
            },
        )

    # 1. Mid-volume tier (50 <= N < 80) invokes mid_volume_hook and gates via frozen eval
    mid_dir = tmp_path / "mid-data"
    mid_cfg = _seed_n_entries(mid_dir, 55)
    mid_hook_called = False

    def spy_mid_hook(
        _cfg: OliveOilConfig,
        entries: list[ReplayBufferEntry],
        _opts: ScheduledTrainOptions,
    ) -> TierHookResult:
        nonlocal mid_hook_called
        mid_hook_called = True
        assert len(entries) == 55
        art_dir = mid_dir / "runs" / "setfit-test-001"
        art_dir.mkdir(parents=True, exist_ok=True)
        return TierHookResult(
            run_id="setfit-test-001",
            candidate_ref="fake/setfit-candidate",
            artifact_dir=str(art_dir),
        )

    with httpx.Client(transport=httpx.MockTransport(mock_transport_handler)) as client:
        mid_report = run_scheduled_train(
            mid_cfg,
            ScheduledTrainOptions(
                adapter="none",
                replay_buffer_path=replay_buffer_path(mid_cfg),
                public_frozen_dir=public_frozen,
            ),
            mid_volume_hook=spy_mid_hook,
            http_client=client,
        )

    assert mid_hook_called is True
    assert mid_report.tier == "setfit_mid"
    assert mid_report.real_audited_count == 55
    assert mid_report.status == "staged_for_shadow"
    assert mid_report.auto_promoted is False

    # 2. Full-replay LoRA tier (N >= 80) invokes custom lora_hook when supplied
    lora_dir = tmp_path / "lora-data"
    lora_cfg = _seed_n_entries(lora_dir, 85)

    lora_hook_called = False

    def spy_lora_hook(
        _cfg: OliveOilConfig,
        entries: list[ReplayBufferEntry],
        _opts: ScheduledTrainOptions,
    ) -> TierHookResult:
        nonlocal lora_hook_called
        lora_hook_called = True
        assert len(entries) == 85
        art_dir = lora_dir / "runs" / "lora-test-001"
        art_dir.mkdir(parents=True, exist_ok=True)
        return TierHookResult(
            run_id="lora-test-001",
            candidate_ref="olive-oil/lora-cand:latest",
            artifact_dir=str(art_dir),
        )

    with httpx.Client(transport=httpx.MockTransport(mock_transport_handler)) as client:
        lora_report = run_scheduled_train(
            lora_cfg,
            ScheduledTrainOptions(
                adapter="none",
                replay_buffer_path=replay_buffer_path(lora_cfg),
                public_frozen_dir=public_frozen,
            ),
            lora_hook=spy_lora_hook,
            http_client=client,
        )

    assert lora_hook_called is True
    assert lora_report.tier == "full_replay_lora"
    assert lora_report.status == "staged_for_shadow"
    assert lora_report.candidate == "olive-oil/lora-cand:latest"
    assert lora_report.auto_promoted is False


def _seed_replay_buffer_n(
    data_dir: Path,
    public_frozen: Path,
    n: int,
    *,
    config: OliveOilConfig,
) -> None:
    recs = [
        FeedbackRecord(
            request=_make_req(
                f"real-lora-{i:04d}",
                request_text=f"Feature update #{i} in service worker.",
                patch=f"diff --git a/src/w_{i}.py b/src/w_{i}.py\n+VAL = {i}\n",
            ),
            outcome=OutcomeKind.MERGED_GOOD if i % 2 == 0 else OutcomeKind.HELD_FIXED,
            expected_reason=HoldReason.OFF_REQUEST if i % 2 == 1 else None,
            expected_quote=(
                Quote(source=QuoteSource.DIFF, text=f"+VAL = {i}") if i % 2 == 1 else None
            ),
        )
        for i in range(n)
    ]
    ingest_records(recs, config, adapter_name="jsonl", public_frozen_dir=public_frozen)


def test_scheduled_train_lora_default_hook_passes_eval_stages_shadow_and_publishes_private_hf(
    tmp_path: Path,
) -> None:
    from olive_oil.training_manifest import load_training_manifest

    data_dir = tmp_path / "data"
    artifact_mirror = tmp_path / "artifact-mirror"
    public_frozen = tmp_path / "frozen_public"
    _write_frozen_suite(public_frozen)

    # Seed N = 200 real audited outcomes (exact default min_real_samples_for_lora threshold)
    seed_cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))
    _seed_replay_buffer_n(data_dir, public_frozen, 200, config=seed_cfg)

    seen_models: list[str] = []

    def tracking_responder(body: dict[str, Any]) -> dict[str, Any]:
        seen_models.append(str(body["model"]))
        return _passing_responder(body)

    with _fake_ollama_server(tracking_responder) as base_url:
        cfg_path = tmp_path / "olive-oil.toml"
        original_toml = (
            f'[storage]\ndata_dir = "{data_dir}"\n\n'
            f'[inference]\nbackend = "ollama"\nbase_url = "{base_url}"\n'
            f'model = "prod/active-judge"\nshadow_model = ""\n\n'
            f'[training]\nprovider = "local"\ninstance_type = "local-gpu"\nspot = false\n'
            f'artifact_bucket = "{artifact_mirror}"\n'
            f'base_model_hf = "AtlaAI/Selene-1-Mini-Llama-3.1-8B"\n'
            f'min_real_samples_for_lora = 200\n'
            f'hf_repo = "EllianCarlos/olive-oil-private-test"\n'
            f"hf_private = true\n"
            f"rare_class_anchors_per_reason = 1\n"
        )
        cfg_path.write_text(original_toml, encoding="utf-8")

        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "scheduled-train",
                "--adapter",
                "none",
                "--lora-dry-run",
                "--publish-hf",
                "--publish-dry-run",
                "--public-frozen-dir",
                str(public_frozen),
                "--format",
                "json",
            ],
            stdout=stdout,
            stderr=stderr,
        )

        assert rc == 0, stderr.getvalue()
        report = json.loads(stdout.getvalue())
        assert report["tier"] == "full_replay_lora"
        assert report["real_audited_count"] == 200
        assert report["status"] == "staged_for_shadow"
        assert report["eval_passed"] is True
        assert report["staged_for_shadow"] is True
        assert report["auto_promoted"] is False
        assert report["manifest_path"] is not None
        assert Path(report["manifest_path"]).is_file()
        assert Path(report["modelfile"]).is_file()
        assert Path(report["cloud_audit_log"]).is_file()

        # Verify VM was unconditionally terminated in the audit log
        audit = json.loads(Path(report["cloud_audit_log"]).read_text(encoding="utf-8"))
        assert audit["vm_terminated"] is True

        # Verify manifest records clean base weights + full replay + privacy + frozen check
        manifest = load_training_manifest(Path(report["manifest_path"]))
        assert manifest.run_kind == "full_replay_lora"
        assert manifest.initialized_from_base_weights is True
        assert manifest.incremental_adapter_used is False
        assert manifest.contains_private_data is True
        assert manifest.frozen_suite_checked is True
        assert manifest.ollama_model_tag == report["candidate"]

        # Verify olive-oil eval queried the imported LoRA candidate tag, NOT prod/active-judge
        assert len(seen_models) == 2
        assert all(m == report["candidate"] for m in seen_models)

        # Verify shadow staging manifest & optional private HF publish dry-run
        staging_file = shadow_staging_path(seed_cfg)
        assert staging_file.is_file()
        staged = ShadowStagingManifest.model_validate_json(
            staging_file.read_text(encoding="utf-8")
        )
        assert staged.tier == "full_replay_lora"
        assert staged.auto_promoted is False
        assert staged.candidate == report["candidate"]
        assert staged.manifest_path == report["manifest_path"]
        assert staged.hf_published_repo == "EllianCarlos/olive-oil-private-test"

        pub = report["publish_summary"]
        assert pub is not None
        assert pub["hf_repo"] == "EllianCarlos/olive-oil-private-test"
        assert pub["private"] is True
        assert Path(pub["model_card_path"]).is_file()

        # Active olive-oil.toml MUST NEVER be auto-promoted or modified
        assert cfg_path.read_text(encoding="utf-8") == original_toml


def test_scheduled_train_lora_rejects_failing_candidate_and_skips_staging_and_hf_publish(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    _write_frozen_suite(public_frozen)

    seed_cfg = OliveOilConfig(
        storage=StorageConfig(data_dir=str(data_dir)),
        training=TrainingConfig(
            provider="local",
            instance_type="local-gpu",
            min_real_samples_for_lora=10,
            hf_repo="EllianCarlos/olive-oil-private-test",
            hf_private=True,
            rare_class_anchors_per_reason=1,
        ),
    )
    _seed_replay_buffer_n(data_dir, public_frozen, 12, config=seed_cfg)

    staging_file = shadow_staging_path(seed_cfg)
    staging_file.parent.mkdir(parents=True, exist_ok=True)
    prior_staging = '{"sentinel": "existing-shadow"}\n'
    staging_file.write_text(prior_staging, encoding="utf-8")

    with _fake_ollama_server(_always_merge_responder) as base_url:
        cfg_path = tmp_path / "olive-oil.toml"
        original_toml = (
            f'[storage]\ndata_dir = "{data_dir}"\n\n'
            f'[inference]\nbackend = "ollama"\nbase_url = "{base_url}"\n'
            f'model = "prod/active-judge"\n\n'
            f'[training]\nprovider = "local"\ninstance_type = "local-gpu"\n'
            f"min_real_samples_for_lora = 10\n"
            f'hf_repo = "EllianCarlos/olive-oil-private-test"\n'
            f"hf_private = true\n"
            f"rare_class_anchors_per_reason = 1\n"
        )
        cfg_path.write_text(original_toml, encoding="utf-8")

        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "scheduled-train",
                "--adapter",
                "none",
                "--lora-dry-run",
                "--publish-hf",
                "--publish-dry-run",
                "--public-frozen-dir",
                str(public_frozen),
                "--format",
                "json",
            ],
            stdout=stdout,
            stderr=stderr,
        )

        assert rc == 1
        report = json.loads(stdout.getvalue())
        assert report["tier"] == "full_replay_lora"
        assert report["status"] == "rejected"
        assert report["eval_passed"] is False
        assert report["staged_for_shadow"] is False
        assert report["auto_promoted"] is False
        assert report["publish_summary"] is None
        assert "critical_hold_recall" in report["failed_gates"]

        # Existing shadow staging & active config remain completely untouched
        assert staging_file.read_text(encoding="utf-8") == prior_staging
        assert cfg_path.read_text(encoding="utf-8") == original_toml


def test_scheduled_train_full_replay_lora_refuses_public_hf_publish_for_private_replay_buffer(
    tmp_path: Path,
) -> None:
    import pytest

    from olive_oil.publish import PrivacyBoundaryError

    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    _write_frozen_suite(public_frozen)

    cfg = OliveOilConfig(
        storage=StorageConfig(data_dir=str(data_dir)),
        training=TrainingConfig(
            provider="local",
            instance_type="local-gpu",
            min_real_samples_for_lora=10,
            hf_repo="EllianCarlos/olive-oil-public-forbidden",
            hf_private=False,
            rare_class_anchors_per_reason=1,
        ),
    )
    _seed_replay_buffer_n(data_dir, public_frozen, 12, config=cfg)

    def mock_transport_handler(http_req: httpx.Request) -> httpx.Response:
        body = json.loads(http_req.content.decode("utf-8"))
        verdict = _passing_responder(body)
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": json.dumps(verdict)},
                "prompt_eval_count": 200,
                "eval_count": 20,
            },
        )

    with (
        httpx.Client(transport=httpx.MockTransport(mock_transport_handler)) as client,
        pytest.raises(PrivacyBoundaryError),
    ):
        run_scheduled_train(
            cfg,
            ScheduledTrainOptions(
                adapter="none",
                replay_buffer_path=replay_buffer_path(cfg),
                public_frozen_dir=public_frozen,
                lora_backend="synthetic-mock",
                lora_export_dry_run=True,
                ollama_importer_mode="mock",
                publish_to_hf=True,
                publish_dry_run=True,
            ),
            http_client=client,
        )

