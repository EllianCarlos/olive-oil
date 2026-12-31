from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from olive_oil.adapters.base import FeedbackRecord, OutcomeKind
from olive_oil.adapters.jsonl import JsonlFeedbackAdapter, load_replay_requests_from_jsonl
from olive_oil.adapters.pizza_delivery import (
    PizzaDeliveryAdapter,
    resolve_pizza_delivery_db_path,
)
from olive_oil.schema import HoldReason


def _sample_request_dict(
    source_id: str = "job-001",
    *,
    caller: str = "github-actions",
    repo: str = "owner/app",
    request_text: str = "Add retry backoff to HTTP client.",
    patch: str = (
        "diff --git a/src/client.py b/src/client.py\n"
        "+++ b/src/client.py\n"
        "+RETRY_DELAY = 2\n"
    ),
    review_text: str = "Looks good to merge.",
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_id": source_id,
        "caller": caller,
        "repo": repo,
        "request": request_text,
        "diff": {
            "files": [
                {
                    "path": "src/client.py",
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
                    "evidence": "src/client.py",
                }
            ],
            "notes": "",
        },
    }


def test_jsonl_adapter_loads_canonical_outcomes_and_aliases(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "feedback.jsonl"
    rows = [
        {
            "schema_version": 1,
            "outcome": "merged_reverted",
            "expected_reason": "off_request",
            "expected_quote": {
                "source": "request",
                "text": "Add retry backoff to HTTP client.",
            },
            "observed_at": "2026-12-30T10:00:00Z",
            "metadata": {"revert_pr_url": "https://github.com/owner/app/pull/42"},
            "request": _sample_request_dict("job-reverted"),
        },
        {
            "schema_version": 1,
            "outcome": "overridden",
            "observed_at": "2026-12-30T11:00:00Z",
            "request": _sample_request_dict("job-overridden"),
        },
        {
            "schema_version": 1,
            "outcome": "confirmed_hold",
            "request": _sample_request_dict("job-fixed"),
        },
        {
            "schema_version": 1,
            "outcome": "good",
            "request": _sample_request_dict("job-good"),
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    adapter = JsonlFeedbackAdapter(jsonl_path)
    records = adapter.load_records()

    assert len(records) == 4
    assert all(isinstance(r, FeedbackRecord) for r in records)
    assert [r.source_id for r in records] == [
        "job-reverted",
        "job-overridden",
        "job-fixed",
        "job-good",
    ]
    assert [r.outcome for r in records] == [
        OutcomeKind.MERGED_REVERTED,
        OutcomeKind.HELD_OVERRIDDEN,
        OutcomeKind.HELD_FIXED,
        OutcomeKind.MERGED_GOOD,
    ]
    assert records[0].expected_reason is not None
    assert records[0].expected_reason.value == "off_request"
    assert records[0].expected_quote is not None
    assert records[0].expected_quote.text == "Add retry backoff to HTTP client."
    assert records[0].metadata["revert_pr_url"] == "https://github.com/owner/app/pull/42"


def test_jsonl_adapter_rejects_author_handoff_and_unknown_outcome(tmp_path: Path) -> None:
    bad_handoff = tmp_path / "handoff.jsonl"
    req = _sample_request_dict("job-handoff")
    req["author_handoff"] = "I promise this PR is completely safe!"
    bad_handoff.write_text(
        json.dumps({"schema_version": 1, "outcome": "merged_good", "request": req}) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="handoff"):
        JsonlFeedbackAdapter(bad_handoff).load_records()

    bad_outcome = tmp_path / "bad_outcome.jsonl"
    bad_outcome.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "outcome": "totally_unknown_status",
                "request": _sample_request_dict("job-bad"),
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="outcome"):
        JsonlFeedbackAdapter(bad_outcome).load_records()


def test_load_replay_requests_from_jsonl_supports_raw_and_wrapped_rows(tmp_path: Path) -> None:
    path = tmp_path / "mixed.jsonl"
    raw_req = _sample_request_dict("raw-001")
    wrapped_row = {
        "schema_version": 1,
        "outcome": "merged_good",
        "request": _sample_request_dict("wrapped-002"),
    }
    path.write_text(
        json.dumps(raw_req) + "\n\n" + json.dumps(wrapped_row) + "\n",
        encoding="utf-8",
    )

    loaded = load_replay_requests_from_jsonl(path)
    assert [r.source_id for r in loaded] == ["raw-001", "wrapped-002"]
    assert loaded[0].outcome == OutcomeKind.UNLABELED
    assert loaded[1].outcome == OutcomeKind.MERGED_GOOD


def _create_pizza_delivery_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE events (
            global_seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id         TEXT NOT NULL UNIQUE,
            job_id     TEXT NOT NULL,
            stage_id   TEXT,
            seq        INTEGER NOT NULL,
            ts_ms      INTEGER NOT NULL,
            actor      TEXT NOT NULL,
            kind       TEXT NOT NULL,
            payload    TEXT NOT NULL,
            UNIQUE (job_id, seq)
        );
        CREATE TRIGGER events_no_update BEFORE UPDATE ON events
        BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;
        CREATE TRIGGER events_no_delete BEFORE DELETE ON events
        BEGIN SELECT RAISE(ABORT, 'events are append-only'); END;

        CREATE TABLE jobs (
            id              TEXT PRIMARY KEY,
            state           TEXT NOT NULL,
            prompt          TEXT NOT NULL,
            repo            TEXT,
            priority        INTEGER NOT NULL DEFAULT 1,
            submitted_at_ms INTEGER NOT NULL,
            last_seq        INTEGER NOT NULL,
            options         TEXT
        );
        """
    )
    return conn


def _add_event(
    conn: sqlite3.Connection,
    *,
    event_id: str,
    job_id: str,
    seq: int,
    ts_ms: int,
    kind: str,
    payload: dict[str, Any],
    actor: str = "daemon",
    stage_id: str | None = None,
) -> None:
    conn.execute(
        """
        INSERT INTO events (id, job_id, stage_id, seq, ts_ms, actor, kind, payload)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (event_id, job_id, stage_id, seq, ts_ms, actor, kind, json.dumps(payload)),
    )


def test_pizza_delivery_adapter_folds_events_and_artifacts_read_only(tmp_path: Path) -> None:
    data_dir = tmp_path / "pizza-delivery"
    data_dir.mkdir()
    db_path = data_dir / "ledger.sqlite3"
    conn = _create_pizza_delivery_db(db_path)

    # Write relative artifacts on disk
    rev_json_rel = "jobs/job-reverted/2-review/review.json"
    rev_json_path = data_dir / rev_json_rel
    rev_json_path.parent.mkdir(parents=True)
    rev_json_path.write_text(
        json.dumps(
            {
                "decision": "approve",
                "would_merge": False,
                "does_what_was_asked": {"answer": "no", "why": "Only added spec markdown"},
                "code_quality": {"answer": "good", "why": "Clean markdown"},
                "findings": [
                    {
                        "blocking": False,
                        "text": (
                            "The branch should simply not be merged, "
                            "as no code changes were needed."
                        ),
                        "evidence": "docs/specs/spec.md",
                    }
                ],
                "criteria": [],
            }
        ),
        encoding="utf-8",
    )

    handoff_rel = "jobs/job-reverted/1-code/handoff.md"
    handoff_path = data_dir / handoff_rel
    handoff_path.parent.mkdir(parents=True)
    handoff_path.write_text(
        "SECRET_AUTHOR_HANDOFF_NARRATIVE: I did everything perfectly please merge!",
        encoding="utf-8",
    )

    rev_md_rel = "jobs/job-fixed/2-review/review.md"
    rev_md_path = data_dir / rev_md_rel
    rev_md_path.parent.mkdir(parents=True)
    rev_md_path.write_text(
        "# Review\n\n## Findings\n"
        "- [blocking] Missing null check in parser (`src/parser.py`)\n"
        "- [non-blocking] Consider renaming helper\n",
        encoding="utf-8",
    )

    ci_fail_rel = "jobs/job-fixed/ci-failure.md"
    (data_dir / ci_fail_rel).write_text(
        "pytest failed: AssertionError in test_parse",
        encoding="utf-8",
    )

    # System event should be ignored
    _add_event(
        conn,
        event_id="e-sys-1",
        job_id="system",
        seq=1,
        ts_ms=1700000000000,
        kind="daemon-started",
        payload={"version": "0.1.0"},
    )

    # Job 1: Merged + reverted (factory-rework review-verdict + verification-recorded + undo-a-job)
    _add_event(
        conn,
        event_id="e1-1",
        job_id="job-reverted",
        seq=1,
        ts_ms=1700000001000,
        kind="job-submitted",
        payload={"prompt": "Remove pipeline spec files from this PR.", "repo": "owner/website"},
        actor="human",
    )
    _add_event(
        conn,
        event_id="e1-2",
        job_id="job-reverted",
        seq=2,
        ts_ms=1700000002000,
        kind="handoff-written",
        payload={"path": handoff_rel},
        actor="agent",
    )
    _add_event(
        conn,
        event_id="e1-3",
        job_id="job-reverted",
        seq=3,
        ts_ms=1700000003000,
        kind="feedback-recorded",
        payload={
            "kind": "assumption",
            "severity": "medium",
            "text": "Kept spec file to satisfy template",
            "alternatives": ["delete spec file"],
            "impact": "Adds unwanted markdown",
        },
        actor="agent",
    )
    _add_event(
        conn,
        event_id="e1-4",
        job_id="job-reverted",
        seq=4,
        ts_ms=1700000004000,
        kind="artifact-recorded",
        payload={"kind": "review-verdict", "path": rev_json_rel, "sha256": "abc"},
        actor="agent",
    )
    _add_event(
        conn,
        event_id="e1-5",
        job_id="job-reverted",
        seq=5,
        ts_ms=1700000005000,
        kind="verification-recorded",
        payload={"command": "bun run build", "exit_code": 0, "output_tail": "Build succeeded"},
        actor="daemon",
    )
    _add_event(
        conn,
        event_id="e1-6",
        job_id="job-reverted",
        seq=6,
        ts_ms=1700000006000,
        kind="sandbox-audit",
        payload={
            "profile_hash": "daemon-ship",
            "mounts": [],
            "egress_allowlist": [],
            "blocked_requests": [],
            "mcp_activations": [],
            "diff_policy_result": "clean",
            "pushed_ref": "refs/heads/job-reverted",
            "pr_url": "https://github.com/owner/website/pull/10",
        },
    )
    _add_event(
        conn,
        event_id="e1-7",
        job_id="job-reverted",
        seq=7,
        ts_ms=1700000007000,
        kind="pr-merged",
        payload={"pr_url": "https://github.com/owner/website/pull/10"},
    )
    _add_event(
        conn,
        event_id="e1-8",
        job_id="job-reverted",
        seq=8,
        ts_ms=1700000008000,
        kind="job-reverted",
        payload={
            "revert_pr_url": "https://github.com/owner/website/pull/11",
            "reason": "reviewer_advised_against",
        },
        actor="human",
    )

    # Job 2: Held + overridden to merge + sensitive diff policy
    _add_event(
        conn,
        event_id="e2-1",
        job_id="job-overridden",
        seq=1,
        ts_ms=1700000010000,
        kind="job-submitted",
        payload={"prompt": "Update flake.nix to add ruff.", "repo": "owner/infra"},
        actor="human",
    )
    _add_event(
        conn,
        event_id="e2-2",
        job_id="job-overridden",
        seq=2,
        ts_ms=1700000011000,
        kind="sandbox-audit",
        payload={
            "profile_hash": "daemon-ship",
            "mounts": [],
            "egress_allowlist": [],
            "blocked_requests": [],
            "mcp_activations": [],
            "diff_policy_result": "sensitive: flake.nix, .github/workflows/ci.yml",
            "pushed_ref": "refs/heads/job-overridden",
            "pr_url": "https://github.com/owner/infra/pull/20",
        },
    )
    _add_event(
        conn,
        event_id="e2-3",
        job_id="job-overridden",
        seq=3,
        ts_ms=1700000012000,
        kind="pr-not-merged",
        payload={
            "pr_url": "https://github.com/owner/infra/pull/20",
            "reason": "diff policy: infrastructure files changed (flake.nix)",
        },
    )
    _add_event(
        conn,
        event_id="e2-4",
        job_id="job-overridden",
        seq=4,
        ts_ms=1700000013000,
        kind="merge-check-overridden",
        payload={"pr_url": "https://github.com/owner/infra/pull/20", "note": "Requested by owner"},
        actor="human",
    )

    # Job 3: Held + fix resolved & later merged (legacy review-report + ci-failure)
    _add_event(
        conn,
        event_id="e3-1",
        job_id="job-fixed",
        seq=1,
        ts_ms=1700000020000,
        kind="job-submitted",
        payload={"prompt": "Fix JSON parser crash.", "repo": "owner/core"},
        actor="human",
    )
    _add_event(
        conn,
        event_id="e3-2",
        job_id="job-fixed",
        seq=2,
        ts_ms=1700000021000,
        kind="artifact-recorded",
        payload={"kind": "review-report", "path": rev_md_rel, "sha256": "def"},
        actor="agent",
    )
    _add_event(
        conn,
        event_id="e3-3",
        job_id="job-fixed",
        seq=3,
        ts_ms=1700000022000,
        kind="artifact-recorded",
        payload={"kind": "ci-failure", "path": ci_fail_rel, "sha256": "ghi"},
        actor="daemon",
    )
    _add_event(
        conn,
        event_id="e3-4",
        job_id="job-fixed",
        seq=4,
        ts_ms=1700000023000,
        kind="pr-not-merged",
        payload={"reason": "the final review still has blocking findings"},
    )
    _add_event(
        conn,
        event_id="e3-5",
        job_id="job-fixed",
        seq=5,
        ts_ms=1700000024000,
        kind="pr-merged",
        payload={"pr_url": "https://github.com/owner/core/pull/30"},
    )

    # Job 4: Clean merged job
    _add_event(
        conn,
        event_id="e4-1",
        job_id="job-good",
        seq=1,
        ts_ms=1700000030000,
        kind="job-submitted",
        payload={"prompt": "Add unit tests for health endpoint.", "repo": "owner/core"},
        actor="human",
    )
    _add_event(
        conn,
        event_id="e4-2",
        job_id="job-good",
        seq=2,
        ts_ms=1700000031000,
        kind="pr-merged",
        payload={"pr_url": "https://github.com/owner/core/pull/31"},
    )

    # Job 5: Auto-merge disabled -> unlabeled (replayable, not mislabeled as hold)
    _add_event(
        conn,
        event_id="e5-1",
        job_id="job-auto-disabled",
        seq=1,
        ts_ms=1700000040000,
        kind="job-submitted",
        payload={"prompt": "Draft refactor PR.", "repo": "owner/core"},
        actor="human",
    )
    _add_event(
        conn,
        event_id="e5-2",
        job_id="job-auto-disabled",
        seq=2,
        ts_ms=1700000041000,
        kind="pr-not-merged",
        payload={"reason": "auto-merge is disabled"},
    )

    conn.commit()
    conn.close()

    # Record DB checksum and enforce OS-level read-only permissions on file & dir
    before_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
    before_mtime = db_path.stat().st_mtime_ns
    os.chmod(db_path, 0o444)
    os.chmod(data_dir, 0o555)
    try:
        adapter = PizzaDeliveryAdapter(db_path)
        records = adapter.load_records()
    finally:
        os.chmod(data_dir, 0o755)
        os.chmod(db_path, 0o644)

    after_sha = hashlib.sha256(db_path.read_bytes()).hexdigest()
    after_mtime = db_path.stat().st_mtime_ns
    assert after_sha == before_sha
    assert after_mtime == before_mtime

    by_id = {r.source_id: r for r in records}
    assert set(by_id) == {
        "job-reverted",
        "job-overridden",
        "job-fixed",
        "job-good",
        "job-auto-disabled",
    }

    # Verify Job 1: reverted merge + review-verdict + verification-recorded + NO handoff narrative
    r1 = by_id["job-reverted"]
    assert r1.outcome == OutcomeKind.MERGED_REVERTED
    assert r1.expected_reason == HoldReason.REVIEWER_ADVISED_AGAINST
    assert r1.request.caller == "pizza-delivery"
    assert r1.request.repo == "owner/website"
    assert r1.request.review.does_what_was_asked is False
    assert r1.request.review.code_quality == "good"
    assert len(r1.request.review.findings) == 1
    assert "should simply not be merged" in r1.request.review.findings[0].text
    assert r1.request.verify is not None
    assert r1.request.verify.command == "bun run build"
    assert r1.request.verify.exit_code == 0
    assert len(r1.request.choices) == 1
    assert r1.request.choices[0].chosen == "Kept spec file to satisfy template"
    assert "SECRET_AUTHOR_HANDOFF_NARRATIVE" not in r1.request.model_dump_json()

    # Verify Job 2: overridden hold + sensitive files parsed from sandbox-audit
    r2 = by_id["job-overridden"]
    assert r2.outcome == OutcomeKind.HELD_OVERRIDDEN
    assert r2.request.diff.sensitive_files == ["flake.nix", ".github/workflows/ci.yml"]

    # Verify Job 3: held + fixed + merged + legacy review.md + ci-failure
    r3 = by_id["job-fixed"]
    assert r3.outcome == OutcomeKind.HELD_FIXED
    assert len(r3.request.review.findings) == 2
    assert r3.request.review.findings[0].severity == "blocking"
    assert "Missing null check" in r3.request.review.findings[0].text
    assert r3.request.verify is not None
    assert r3.request.verify.exit_code == 1
    assert "AssertionError" in r3.request.verify.output_tail

    # Verify Job 4 & Job 5
    assert by_id["job-good"].outcome == OutcomeKind.MERGED_GOOD
    assert by_id["job-auto-disabled"].outcome == OutcomeKind.UNLABELED


def test_resolve_pizza_delivery_db_path_precedence(tmp_path: Path) -> None:
    custom = tmp_path / "custom-pd"
    assert resolve_pizza_delivery_db_path(
        env={"PIZZA_DELIVERY_DATA_DIR": str(custom)}
    ) == custom / "ledger.sqlite3"

    xdg = tmp_path / "xdg-data"
    assert resolve_pizza_delivery_db_path(
        env={"XDG_DATA_HOME": str(xdg), "HOME": str(tmp_path / "home")}
    ) == xdg / "pizza-delivery" / "ledger.sqlite3"

    home = tmp_path / "home"
    assert resolve_pizza_delivery_db_path(
        env={"HOME": str(home)}
    ) == home / ".local" / "share" / "pizza-delivery" / "ledger.sqlite3"


def test_pizza_delivery_adapter_handles_missing_artifacts_and_extensible_events(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "ledger.sqlite3"
    conn = _create_pizza_delivery_db(db_path)

    # Job with missing artifact files, diff-recorded, feedback-dismissed, and remote-action override
    _add_event(
        conn,
        event_id="x1",
        job_id="job-ext-1",
        seq=1,
        ts_ms=1700000100000,
        kind="job-submitted",
        payload={"prompt": "Rename workflow file.", "repo": "owner/ext"},
    )
    _add_event(
        conn,
        event_id="x2",
        job_id="job-ext-1",
        seq=2,
        ts_ms=1700000101000,
        kind="artifact-recorded",
        payload={"kind": "review-report", "path": "jobs/job-ext-1/does-not-exist.md"},
    )
    _add_event(
        conn,
        event_id="x3",
        job_id="job-ext-1",
        seq=3,
        ts_ms=1700000102000,
        kind="diff-recorded",
        payload={
            "files": [
                {
                    "path": "scripts/ci.yml",
                    "old_path": ".github/workflows/ci.yml",
                    "status": "renamed",
                    "additions": 2,
                    "deletions": 1,
                }
            ],
            "patch_summary": "diff --git a/.github/workflows/ci.yml b/scripts/ci.yml\n+name: ci\n",
        },
    )
    _add_event(
        conn,
        event_id="x4",
        job_id="job-ext-1",
        seq=4,
        ts_ms=1700000103000,
        kind="feedback-dismissed",
        payload={"entry": "risk-1"},
    )
    _add_event(
        conn,
        event_id="x5",
        job_id="job-ext-1",
        seq=5,
        ts_ms=1700000104000,
        kind="remote-action",
        payload={"email": "owner@example.com", "action": "override-merge"},
        actor="remote-human",
    )

    # Job with explicit audit-marked event
    _add_event(
        conn,
        event_id="y1",
        job_id="job-ext-2",
        seq=1,
        ts_ms=1700000200000,
        kind="job-submitted",
        payload={"prompt": "Add metrics exporter.", "repo": "owner/ext"},
    )
    _add_event(
        conn,
        event_id="y2",
        job_id="job-ext-2",
        seq=2,
        ts_ms=1700000201000,
        kind="audit-marked",
        payload={"outcome": "confirmed_hold", "notes": "Verified catch"},
        actor="human",
    )

    conn.commit()
    conn.close()

    by_id = {r.source_id: r for r in PizzaDeliveryAdapter(db_path).load_records()}
    r1 = by_id["job-ext-1"]
    assert r1.outcome == OutcomeKind.HELD_OVERRIDDEN
    # Sensitive rename old_path was automatically detected!
    assert ".github/workflows/ci.yml" in r1.request.diff.sensitive_files
    assert r1.metadata["dismissed_feedback"] == ["risk-1"]

    r2 = by_id["job-ext-2"]
    assert r2.outcome == OutcomeKind.HELD_FIXED
    assert r2.metadata["audit_notes"] == "Verified catch"


