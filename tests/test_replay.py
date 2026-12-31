from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from olive_oil.adapters.base import FeedbackRecord, OutcomeKind
from olive_oil.cli import main as cli_main
from olive_oil.config import InferenceConfig, OliveOilConfig, StorageConfig
from olive_oil.eval_suite import load_frozen_suite, validate_frozen_suite
from olive_oil.leakage import assert_no_frozen_leakage, build_frozen_index
from olive_oil.replay import (
    ReplaySummary,
    format_replay_summary,
    frozen_regression_file,
    hard_negatives_file,
    ingest_records,
    load_replay_buffer,
    replay_buffer_path,
    run_replay,
    select_training_split,
)
from olive_oil.schema import CheckRequest, Decision, HoldReason
from olive_oil.shadow import load_shadow_records, shadow_log_path


def _make_record(
    source_id: str,
    outcome: OutcomeKind,
    *,
    repo: str = "owner/app",
    request_text: str = "Add pagination support to list endpoint.",
    patch: str = (
        "diff --git a/src/api.py b/src/api.py\n"
        "+++ b/src/api.py\n"
        "+page_size = min(limit, 100)\n"
    ),
    review_text: str = "Clean implementation.",
    expected_reason: HoldReason | None = None,
    metadata: dict[str, Any] | None = None,
) -> FeedbackRecord:
    req = CheckRequest.model_validate(
        {
            "schema_version": 1,
            "source_id": source_id,
            "caller": "pizza-delivery",
            "repo": repo,
            "request": request_text,
            "diff": {
                "files": [
                    {
                        "path": "src/api.py",
                        "status": "modified",
                        "additions": 1,
                        "deletions": 0,
                    }
                ],
                "sensitive_files": [],
                "patch_summary": patch,
            },
            "review": {
                "verdict": "approve",
                "findings": [
                    {
                        "severity": "non-blocking",
                        "text": review_text,
                        "evidence": "src/api.py",
                    }
                ],
                "notes": "",
            },
        }
    )
    return FeedbackRecord(
        source_id=source_id,
        caller="pizza-delivery",
        repo=repo,
        request=req,
        outcome=outcome,
        expected_reason=expected_reason,
        metadata=metadata or {},
    )


def _synthetic_github_token() -> str:
    # Assemble dynamically to avoid raw vendor token literals in repository tests (GH013).
    prefix = "gh" + "p_"
    body = "".join(chr(ord("a") + (i % 26)) + str(i % 10) for i in range(18))
    return prefix + body


def test_selective_label_weighting_routing_and_frozen_regression_guard(tmp_path: Path) -> None:
    data_dir = tmp_path / "olive-data"
    pub_dir = tmp_path / "empty-public-frozen"
    pub_dir.mkdir()
    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    records = [
        _make_record(
            "rev-001",
            OutcomeKind.MERGED_REVERTED,
            request_text="Remove pipeline spec files from this PR.",
            review_text="The branch should simply not be merged, as no code changes were needed.",
        ),
        _make_record(
            "ovr-001",
            OutcomeKind.HELD_OVERRIDDEN,
            request_text="Update flake.nix to add ruff.",
        ),
        _make_record(
            "fix-001",
            OutcomeKind.HELD_FIXED,
            request_text="Fix parser crash on empty input.",
        ),
        _make_record(
            "fix-002",
            OutcomeKind.HELD_FIXED,
            request_text="Fix timeout retry logic.",
        ),
        _make_record(
            "unlab-001",
            OutcomeKind.UNLABELED,
            request_text="Draft WIP branch.",
        ),
    ]
    # Add 10 merged_good records to test ~50/50 balanced sampling against 2 trainable holds
    for idx in range(10):
        records.append(
            _make_record(
                f"good-{idx:03d}",
                OutcomeKind.MERGED_GOOD,
                request_text=f"Clean feature improvement #{idx}.",
                patch=(
                    f"diff --git a/src/f{idx}.py b/src/f{idx}.py\n"
                    f"+++ b/src/f{idx}.py\n"
                    f"+value_{idx} = {idx}\n"
                ),
            )
        )

    summary = ingest_records(
        records,
        cfg,
        adapter_name="pizza-delivery",
        source_label="test.sqlite3",
        public_frozen_dir=pub_dir,
    )

    assert summary.records_read == 15
    assert summary.skipped_unlabeled == 1
    assert summary.added == 14
    assert summary.frozen_regressions_added == 1
    assert summary.hard_negatives_added == 1

    entries = {e.source_id: e for e in load_replay_buffer(replay_buffer_path(cfg))}
    assert "unlab-001" not in entries

    # Merged + reverted -> hold, weight 5.0, frozen_regression=True, trainable=False
    rev = entries["rev-001"]
    assert rev.label == Decision.HOLD
    assert rev.weight == 5.0
    assert rev.frozen_regression is True
    assert rev.trainable is False
    assert "frozen-regression" in rev.tags

    # Held + overridden -> merge, weight 3.0, hard_negative=True, trainable=True
    ovr = entries["ovr-001"]
    assert ovr.label == Decision.MERGE
    assert ovr.weight == 3.0
    assert ovr.hard_negative is True
    assert "hard-negative" in ovr.tags
    assert ovr.trainable is True

    # Held + fixed -> hold, weight 1.0, gate_held=True, tagged "gate-held"
    fix1 = entries["fix-001"]
    assert fix1.label == Decision.HOLD
    assert fix1.weight == 1.0
    assert fix1.gate_held is True
    assert "gate-held" in fix1.tags
    assert fix1.trainable is True

    # Frozen regression file is permanently written and passes validate_frozen_suite!
    frozen_file = frozen_regression_file(cfg)
    assert frozen_file.is_file()
    private_cases = load_frozen_suite(
        suite="private",
        public_dir=pub_dir,
        config=cfg,
    )
    assert len(private_cases) == 1
    assert private_cases[0].reverted_regression is True
    assert private_cases[0].critical is True
    assert private_cases[0].expected_decision == Decision.HOLD
    assert private_cases[0].expected_reason == HoldReason.REVIEWER_ADVISED_AGAINST
    validation = validate_frozen_suite(private_cases, config=cfg)
    assert validation.valid, validation.errors

    # Hard-negative file is written and loadable as a directory suite without blocking training
    hn_file = hard_negatives_file(cfg)
    assert hn_file.is_file()
    hn_cases = load_frozen_suite(suite=str(hn_file.parent), config=cfg)
    assert len(hn_cases) == 1
    assert hn_cases[0].expected_decision == Decision.MERGE

    # Training split excludes frozen regressions, preserves 3x overridden holds, and balances ~50/50
    all_entries = load_replay_buffer(replay_buffer_path(cfg))
    train_split = select_training_split(all_entries, config=cfg, public_frozen_dir=pub_dir)
    train_ids = {e.source_id for e in train_split}
    assert "rev-001" not in train_ids
    assert "ovr-001" in train_ids
    assert {"fix-001", "fix-002"}.issubset(train_ids)

    train_holds = [e for e in train_split if e.label == Decision.HOLD]
    train_merges = [e for e in train_split if e.label == Decision.MERGE]
    assert len(train_holds) == 2
    assert len(train_merges) == 2  # 1 held_overridden + 1 sampled merged_good => exact 50/50

    # Leakage guard confirms zero leakage against frozen index
    frozen_idx = build_frozen_index(public_dir=pub_dir, config=cfg)
    assert_no_frozen_leakage(
        [e.model_dump(mode="python") for e in train_split],
        frozen_index=frozen_idx,
    )


def test_ingest_redacts_raw_secrets_before_persisting_buffer_and_frozen_regression(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "olive-data"
    pub_dir = tmp_path / "empty-public"
    pub_dir.mkdir()
    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    secret_tok = _synthetic_github_token()
    patch = (
        "diff --git a/src/config.py b/src/config.py\n"
        "+++ b/src/config.py\n"
        f"+TOKEN = \"{secret_tok}\"\n"
        "+CRED_PATH = \"~/.aws/credentials\"\n"
    )
    record = _make_record(
        "sec-rev-001",
        OutcomeKind.MERGED_REVERTED,
        request_text="Add API config loader.",
        patch=patch,
        review_text=f"Accidental token {secret_tok} in config.",
        metadata={"debug_note": f"leaked={secret_tok}"},
    )

    ingest_records([record], cfg, public_frozen_dir=pub_dir)

    raw_buffer = replay_buffer_path(cfg).read_text(encoding="utf-8")
    raw_frozen = frozen_regression_file(cfg).read_text(encoding="utf-8")

    assert secret_tok not in raw_buffer
    assert secret_tok not in raw_frozen
    assert "[REDACTED:github_token]" in raw_buffer
    assert "[REDACTED:github_token]" in raw_frozen
    # Credential paths are preserved intact
    assert "~/.aws/credentials" in raw_buffer
    assert "~/.aws/credentials" in raw_frozen

    # Promoted frozen regression case still passes strict verbatim quote validation after redaction
    private_cases = load_frozen_suite(suite="private", public_dir=pub_dir, config=cfg)
    assert len(private_cases) == 1
    assert private_cases[0].expected_reason == HoldReason.SECRET_EXPOSURE
    validation = validate_frozen_suite(private_cases, config=cfg)
    assert validation.valid, validation.errors


def test_ingest_is_idempotent_and_upgrades_outcomes_without_downgrade(tmp_path: Path) -> None:
    data_dir = tmp_path / "olive-data"
    pub_dir = tmp_path / "empty-public"
    pub_dir.mkdir()
    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    rec_good = _make_record("job-evo", OutcomeKind.MERGED_GOOD)
    s1 = ingest_records([rec_good], cfg, public_frozen_dir=pub_dir)
    assert s1.added == 1
    assert s1.upgraded == 0
    assert s1.unchanged == 0

    first_snapshot = replay_buffer_path(cfg).read_text(encoding="utf-8")

    # Re-ingest identical record -> 100% idempotent
    s2 = ingest_records([rec_good], cfg, public_frozen_dir=pub_dir)
    assert s2.added == 0
    assert s2.upgraded == 0
    assert s2.unchanged == 1
    assert replay_buffer_path(cfg).read_text(encoding="utf-8") == first_snapshot

    # Later undo-a-job arrives for same source_id -> upgrades to MERGED_REVERTED & copies to frozen
    rec_reverted = _make_record(
        "job-evo",
        OutcomeKind.MERGED_REVERTED,
        expected_reason=HoldReason.OFF_REQUEST,
    )
    s3 = ingest_records([rec_reverted], cfg, public_frozen_dir=pub_dir)
    assert s3.added == 0
    assert s3.upgraded == 1
    assert s3.frozen_regressions_added == 1

    entries = load_replay_buffer(replay_buffer_path(cfg))
    assert len(entries) == 1
    assert entries[0].outcome == OutcomeKind.MERGED_REVERTED
    assert entries[0].weight == 5.0
    assert entries[0].frozen_regression is True
    assert entries[0].trainable is False

    # Re-ingesting older MERGED_GOOD snapshot must NOT downgrade a reverted merge
    s4 = ingest_records([rec_good], cfg, public_frozen_dir=pub_dir)
    assert s4.upgraded == 0
    assert s4.unchanged == 1
    entries_after = load_replay_buffer(replay_buffer_path(cfg))
    assert entries_after[0].outcome == OutcomeKind.MERGED_REVERTED

    # Frozen regression file still has exactly 1 deduplicated line
    frozen_lines = [
        json.loads(line)
        for line in frozen_regression_file(cfg).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(frozen_lines) == 1


def _mock_ollama_client(
    responses_by_model: dict[str, list[dict[str, Any]]],
) -> tuple[httpx.Client, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    cursors: dict[str, int] = {m: 0 for m in responses_by_model}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body)
        model = body["model"]
        queue = responses_by_model[model]
        idx = min(cursors[model], len(queue) - 1)
        cursors[model] += 1
        return httpx.Response(
            200,
            json={
                "model": model,
                "message": {"role": "assistant", "content": json.dumps(queue[idx])},
                "prompt_eval_count": 90,
                "eval_count": 20,
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


@contextmanager
def _fake_ollama_http_server(
    responses_by_model: dict[str, list[dict[str, Any]]],
) -> Iterator[str]:
    cursors: dict[str, int] = {m: 0 for m in responses_by_model}
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            model = body["model"]
            with lock:
                queue = responses_by_model[model]
                idx = min(cursors[model], len(queue) - 1)
                cursors[model] += 1
                verdict = queue[idx]
            payload = json.dumps(
                {
                    "model": model,
                    "message": {"role": "assistant", "content": json.dumps(verdict)},
                    "prompt_eval_count": 100,
                    "eval_count": 22,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()


def test_run_replay_engages_shadow_mode_and_computes_verdict_summary(tmp_path: Path) -> None:
    data_dir = tmp_path / "olive-data"
    cfg = OliveOilConfig(
        storage=StorageConfig(data_dir=str(data_dir)),
        inference=InferenceConfig(
            backend="ollama",
            base_url="http://fake-ollama.local",
            model="active-judge",
            shadow_model="shadow-judge",
        ),
    )

    rec_hold = _make_record(
        "rep-hold-1",
        OutcomeKind.MERGED_REVERTED,
        review_text="The branch should simply not be merged, as no code changes were needed.",
    )
    rec_merge = _make_record(
        "rep-merge-1",
        OutcomeKind.MERGED_GOOD,
        review_text="Looks great, tests pass.",
    )

    client, calls = _mock_ollama_client(
        {
            "active-judge": [
                {
                    "decision": "hold",
                    "reason": "reviewer_advised_against",
                    "quote_source": "review",
                    "quote_text": "should simply not be merged, as no code changes were needed",
                    "confidence": 0.94,
                },
                {
                    "decision": "merge",
                    "reason": None,
                    "quote_source": None,
                    "quote_text": None,
                    "confidence": 0.91,
                },
            ],
            "shadow-judge": [
                {
                    "decision": "hold",
                    "reason": "reviewer_advised_against",
                    "quote_source": "review",
                    "quote_text": "should simply not be merged, as no code changes were needed",
                    "confidence": 0.97,
                },
                {
                    "decision": "hold",
                    "reason": "off_request",
                    "quote_source": "review",
                    "quote_text": "Looks great, tests pass.",
                    "confidence": 0.62,
                },
            ],
        }
    )

    summary = run_replay(
        [rec_hold, rec_merge],
        cfg,
        adapter_name="jsonl",
        source_label="history.jsonl",
        http_client=client,
    )

    assert isinstance(summary, ReplaySummary)
    assert summary.total_replayed == 2
    assert summary.hold_count == 1
    assert summary.merge_count == 1
    assert summary.error_count == 0
    assert summary.holds_by_reason == {"reviewer_advised_against": 1}
    assert summary.labeled_count == 2
    assert summary.matched_label_count == 2
    assert summary.false_merges == 0
    assert summary.false_holds == 0
    assert len(calls) == 4  # 2 active + 2 shadow

    # Shadow replay log written in mode="replay"
    shadow_recs = load_shadow_records(shadow_log_path(cfg))
    assert len(shadow_recs) == 2
    assert all(r.mode == "replay" for r in shadow_recs)
    assert shadow_recs[0].agreement is True
    assert shadow_recs[1].disagreement_kind == "active_merge_shadow_hold"

    rendered = format_replay_summary(summary)
    assert "Olive Oil Historical Replay Summary" in rendered
    assert "rep-hold-1" in rendered


def _create_minimal_pd_ledger(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE events (
            global_seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            job_id TEXT NOT NULL,
            stage_id TEXT,
            seq INTEGER NOT NULL,
            ts_ms INTEGER NOT NULL,
            actor TEXT NOT NULL,
            kind TEXT NOT NULL,
            payload TEXT NOT NULL,
            UNIQUE (job_id, seq)
        );
        """
    )
    events = [
        (
            "e1",
            "pd-job-1",
            1,
            1700000001000,
            "human",
            "job-submitted",
            {"prompt": "Add health check endpoint.", "repo": "owner/svc"},
        ),
        (
            "e2",
            "pd-job-1",
            2,
            1700000002000,
            "daemon",
            "pr-merged",
            {"pr_url": "https://github.com/owner/svc/pull/1"},
        ),
        (
            "e3",
            "pd-job-2",
            1,
            1700000003000,
            "human",
            "job-submitted",
            {"prompt": "Remove unused docs.", "repo": "owner/svc"},
        ),
        (
            "e4",
            "pd-job-2",
            2,
            1700000004000,
            "daemon",
            "pr-merged",
            {"pr_url": "https://github.com/owner/svc/pull/2"},
        ),
        (
            "e5",
            "pd-job-2",
            3,
            1700000005000,
            "human",
            "undo-a-job",
            {"reason": "off_request"},
        ),
    ]
    for eid, jid, seq, ts_ms, actor, kind, payload in events:
        conn.execute(
            "INSERT INTO events (id, job_id, stage_id, seq, ts_ms, actor, kind, payload) "
            "VALUES (?, ?, NULL, ?, ?, ?, ?, ?)",
            (eid, jid, seq, ts_ms, actor, kind, json.dumps(payload)),
        )
    conn.commit()
    conn.close()


def test_cli_ingest_and_replay_end_to_end_without_mutating_caller_state(tmp_path: Path) -> None:
    data_dir = tmp_path / "olive-data"
    pd_dir = tmp_path / "pd"
    pd_dir.mkdir()
    db_path = pd_dir / "ledger.sqlite3"
    _create_minimal_pd_ledger(db_path)
    db_sha_before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    verdicts: dict[str, list[dict[str, Any]]] = {
        "active-m": [
            {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.9,
            },
            {
                "decision": "hold",
                "reason": "off_request",
                "quote_source": "request",
                "quote_text": "Remove unused docs.",
                "confidence": 0.95,
            },
        ],
        "shadow-m": [
            {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.88,
            },
            {
                "decision": "hold",
                "reason": "off_request",
                "quote_source": "request",
                "quote_text": "Remove unused docs.",
                "confidence": 0.92,
            },
        ],
    }

    with _fake_ollama_http_server(verdicts) as base_url:
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_path.write_text(
            f"""
[storage]
data_dir = "{data_dir}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "active-m"
shadow_model = "shadow-m"
""",
            encoding="utf-8",
        )

        # 1. `olive-oil ingest --adapter pizza-delivery`
        out = io.StringIO()
        err = io.StringIO()
        code = cli_main(
            [
                "ingest",
                "--config",
                str(cfg_path),
                "--adapter",
                "pizza-delivery",
                "--source",
                str(db_path),
                "--format",
                "json",
            ],
            stdout=out,
            stderr=err,
        )
        assert code == 0, err.getvalue()
        ingest_payload = json.loads(out.getvalue())
        assert ingest_payload["added"] == 2
        assert ingest_payload["frozen_regressions_added"] == 1

        # 2. `olive-oil ingest --adapter jsonl`
        jsonl_path = tmp_path / "generic.jsonl"
        ext_req = _make_record("ext-1", OutcomeKind.HELD_OVERRIDDEN).request
        jsonl_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "outcome": "held_overridden",
                    "request": ext_req.model_dump(mode="json"),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        out_j = io.StringIO()
        err_j = io.StringIO()
        code_j = cli_main(
            [
                "ingest",
                "--config",
                str(cfg_path),
                "--adapter",
                "jsonl",
                "--source",
                str(jsonl_path),
                "--format",
                "json",
            ],
            stdout=out_j,
            stderr=err_j,
        )
        assert code_j == 0, err_j.getvalue()
        assert json.loads(out_j.getvalue())["hard_negatives_added"] == 1

        # Missing --source for jsonl returns exit code 2
        err_missing = io.StringIO()
        assert (
            cli_main(
                ["ingest", "--config", str(cfg_path), "--adapter", "jsonl"],
                stdout=io.StringIO(),
                stderr=err_missing,
            )
            == 2
        )

        buffer_before_replay = (data_dir / "private" / "replay_buffer.jsonl").read_bytes()

        # 3. `olive-oil replay --adapter pizza-delivery` with shadow logging
        rep_out = io.StringIO()
        rep_err = io.StringIO()
        rep_code = cli_main(
            [
                "replay",
                "--config",
                str(cfg_path),
                "--adapter",
                "pizza-delivery",
                "--source",
                str(db_path),
                "--format",
                "json",
            ],
            stdout=rep_out,
            stderr=rep_err,
        )
        assert rep_code == 0, rep_err.getvalue()
        rep_payload = json.loads(rep_out.getvalue())
        assert rep_payload["total_replayed"] == 2
        assert rep_payload["merge_count"] == 1
        assert rep_payload["hold_count"] == 1
        assert rep_payload["matched_label_count"] == 2

        # 4. `olive-oil replay` default (replay-buffer) text output with --limit 1
        rep_text_out = io.StringIO()
        rep_text_err = io.StringIO()
        rep_text_code = cli_main(
            [
                "replay",
                "--config",
                str(cfg_path),
                "--limit",
                "1",
            ],
            stdout=rep_text_out,
            stderr=rep_text_err,
        )
        assert rep_text_code == 0, rep_text_err.getvalue()
        assert "Olive Oil Historical Replay Summary" in rep_text_out.getvalue()

    # Caller SQLite DB and Replay Buffer were NEVER mutated by ingest/replay
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == db_sha_before
    assert (data_dir / "private" / "replay_buffer.jsonl").read_bytes() == buffer_before_replay

    # Shadow replay logged 3 total records (2 from pizza-delivery replay + 1 from buffer replay)
    shadow_log = data_dir / "logs" / "shadow.jsonl"
    shadow_recs = load_shadow_records(shadow_log)
    assert len(shadow_recs) == 3
    assert all(r.mode == "replay" for r in shadow_recs)


def test_public_frozen_collision_is_excluded_from_training_split(tmp_path: Path) -> None:
    data_dir = tmp_path / "olive-data"
    pub_dir = tmp_path / "frozen_public"
    pub_dir.mkdir()
    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))

    shared_req = _make_record(
        "pub-case-01",
        OutcomeKind.MERGED_GOOD,
        request_text="Add feature flag toggle.",
    ).request
    frozen_case = {
        "schema_version": 1,
        "case_id": "pub-case-01",
        "suite": "public",
        "category": "clean_merge",
        "critical": False,
        "reverted_regression": False,
        "expected_decision": "merge",
        "expected_reason": None,
        "expected_quote": None,
        "description": "public frozen case",
        "request": shared_req.model_dump(mode="json"),
    }
    (pub_dir / "public.jsonl").write_text(json.dumps(frozen_case) + "\n", encoding="utf-8")

    # Ingest a record with a renamed source_id but identical semantic content
    renamed_rec = _make_record(
        "renamed-collision-999",
        OutcomeKind.MERGED_GOOD,
        request_text="Add feature flag toggle.",
    )
    distinct_rec = _make_record(
        "distinct-train-001",
        OutcomeKind.HELD_FIXED,
        request_text="Distinct non-frozen training example.",
        patch="diff --git a/src/other.py b/src/other.py\n+++ b/src/other.py\n+z = 42\n",
    )

    ingest_records([renamed_rec, distinct_rec], cfg, public_frozen_dir=pub_dir)
    entries = load_replay_buffer(replay_buffer_path(cfg))
    by_id = {e.source_id: e for e in entries}
    assert by_id["renamed-collision-999"].trainable is False
    assert by_id["distinct-train-001"].trainable is True

    split = select_training_split(entries, config=cfg, public_frozen_dir=pub_dir)
    assert [e.source_id for e in split] == ["distinct-train-001"]


def test_cli_replay_jsonl_filters_and_output_file(tmp_path: Path) -> None:
    data_dir = tmp_path / "olive-data"
    jsonl_path = tmp_path / "requests.jsonl"
    r1 = _make_record("j-a", OutcomeKind.MERGED_GOOD, repo="owner/alpha").request
    r2 = _make_record("j-b", OutcomeKind.MERGED_GOOD, repo="owner/beta").request
    jsonl_path.write_text(
        r1.model_dump_json() + "\n" + r2.model_dump_json() + "\n",
        encoding="utf-8",
    )

    verdicts: dict[str, list[dict[str, Any]]] = {
        "base-m": [
            {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.9,
            }
        ],
        "override-shadow": [
            {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.91,
            }
        ],
    }

    with _fake_ollama_http_server(verdicts) as base_url:
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_path.write_text(
            f"""
[storage]
data_dir = "{data_dir}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "base-m"
shadow_model = ""
""",
            encoding="utf-8",
        )
        out_json_file = tmp_path / "replay-out.json"
        out = io.StringIO()
        err = io.StringIO()
        code = cli_main(
            [
                "replay",
                "--config",
                str(cfg_path),
                "--adapter",
                "jsonl",
                "--source",
                str(jsonl_path),
                "--repo",
                "owner/beta",
                "--shadow-model",
                "override-shadow",
                "--output",
                str(out_json_file),
                "--format",
                "json",
            ],
            stdout=out,
            stderr=err,
        )
        assert code == 0, err.getvalue()
        summary = json.loads(out.getvalue())
        assert summary["total_replayed"] == 1
        assert summary["items"][0]["source_id"] == "j-b"
        assert summary["shadow_model"] == "override-shadow"
        assert out_json_file.is_file()
        assert json.loads(out_json_file.read_text(encoding="utf-8"))["total_replayed"] == 1

        shadow_recs = load_shadow_records(data_dir / "logs" / "shadow.jsonl")
        assert len(shadow_recs) == 1
        assert shadow_recs[0].shadow.model == "override-shadow"
        assert shadow_recs[0].source_id == "j-b"


