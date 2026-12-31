"""Strictly read-only SQLite feedback adapter for `pizza-delivery` ledgers.

Honors pizza-delivery ADR-0002 by treating the append-only ``events`` table
(folded in ``global_seq`` order) as the primary source of truth and opening the
SQLite database exclusively with ``?mode=ro`` plus ``PRAGMA query_only = ON``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from olive_oil.adapters.base import (
    FeedbackAdapter,
    FeedbackRecord,
    OutcomeKind,
    normalize_outcome,
)
from olive_oil.schema import (
    CheckRequest,
    ChoiceItem,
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
from olive_oil.signals import is_sensitive_path

__all__ = [
    "PizzaDeliveryAdapter",
    "resolve_pizza_delivery_db_path",
]

_MAX_ARTIFACT_BYTES = 256 * 1024
_OUTPUT_TAIL_MAX_CHARS = 4000
_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")
_REVIEW_BULLET_RE = re.compile(
    r"^\s*[-*]\s*\[(blocking|non-blocking|warning|info)\]\s*(.+)$",
    re.IGNORECASE,
)
_BACKTICK_EVIDENCE_RE = re.compile(r"\(`([^`]+)`\)\s*$")
_NON_GATE_NOT_MERGED_SUBSTRINGS = (
    "auto-merge is disabled",
    "automerge is disabled",
    "draft pull request",
    "draft pr",
)
_REVERT_EVENT_KINDS = frozenset(
    {
        "job-reverted",
        "pr-reverted",
        "undo-a-job",
        "merge-check-wrong",
    }
)
_OVERRIDE_EVENT_KINDS = frozenset(
    {
        "merge-check-overridden",
        "merge-overridden",
    }
)
_AUDIT_EVENT_KINDS = frozenset(
    {
        "audit-marked",
        "merge-check-audited",
    }
)


def resolve_pizza_delivery_db_path(
    source: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the `pizza-delivery` SQLite ledger path using its config precedence.

    Precedence when ``source`` is omitted:
    1. ``$PIZZA_DELIVERY_DATA_DIR/ledger.sqlite3``
    2. ``$XDG_DATA_HOME/pizza-delivery/ledger.sqlite3``
    3. ``$HOME/.local/share/pizza-delivery/ledger.sqlite3``
    """
    if source is not None:
        candidate = Path(source).expanduser()
        if candidate.is_dir():
            return candidate / "ledger.sqlite3"
        return candidate

    active_env = os.environ if env is None else env
    pd_data_dir = active_env.get("PIZZA_DELIVERY_DATA_DIR", "").strip()
    if pd_data_dir:
        return Path(pd_data_dir).expanduser() / "ledger.sqlite3"

    xdg_data = active_env.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return Path(xdg_data).expanduser() / "pizza-delivery" / "ledger.sqlite3"

    home = active_env.get("HOME", "").strip()
    base = Path(home).expanduser() if home else Path.home()
    return base / ".local" / "share" / "pizza-delivery" / "ledger.sqlite3"


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open SQLite strictly read-only (`mode=ro` URI + `PRAGMA query_only = ON`)."""
    resolved = db_path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"pizza-delivery SQLite ledger not found: {resolved}")
    uri = f"file:{quote(str(resolved), safe='/')}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def _ms_to_iso(ts_ms: int | None) -> str | None:
    if ts_ms is None:
        return None
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).isoformat()


def _safe_read_artifact(artifacts_dir: Path | None, rel_path: str | None) -> str | None:
    if artifacts_dir is None or not rel_path or not isinstance(rel_path, str):
        return None
    cleaned = rel_path.strip()
    if not cleaned:
        return None
    try:
        root = artifacts_dir.expanduser().resolve()
        candidate = (root / cleaned).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            return None
        raw = candidate.read_bytes()[:_MAX_ARTIFACT_BYTES]
        return raw.decode("utf-8", errors="replace")
    except OSError:
        return None


def _parse_review_verdict_json(raw_text: str) -> ReviewPayload | None:
    try:
        data = json.loads(raw_text)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None

    verdict = str(data.get("decision") or data.get("verdict") or "approve")

    does_what_was_asked: bool | None = None
    notes_parts: list[str] = []
    dwwa = data.get("does_what_was_asked")
    if isinstance(dwwa, dict):
        answer = str(dwwa.get("answer", "")).strip().lower()
        if answer == "yes":
            does_what_was_asked = True
        elif answer == "no":
            does_what_was_asked = False
        why = str(dwwa.get("why", "")).strip()
        if why:
            notes_parts.append(f"does_what_was_asked: {why}")
    elif isinstance(dwwa, bool):
        does_what_was_asked = dwwa

    code_quality: str | None = None
    cq = data.get("code_quality")
    if isinstance(cq, dict):
        cq_ans = str(cq.get("answer", "")).strip()
        if cq_ans:
            code_quality = cq_ans
        cq_why = str(cq.get("why", "")).strip()
        if cq_why:
            notes_parts.append(f"code_quality: {cq_why}")
    elif isinstance(cq, str) and cq.strip():
        code_quality = cq.strip()

    findings: list[ReviewFinding] = []
    raw_findings = data.get("findings")
    if isinstance(raw_findings, list):
        for item in raw_findings:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text", "")).strip()
            if not text:
                continue
            if "severity" in item and isinstance(item["severity"], str):
                severity = item["severity"].strip() or "non-blocking"
            else:
                severity = "blocking" if bool(item.get("blocking")) else "non-blocking"
            evidence = str(item.get("evidence", "")).strip()
            findings.append(ReviewFinding(severity=severity, text=text, evidence=evidence))

    raw_notes = str(data.get("notes", "")).strip()
    if raw_notes:
        notes_parts.append(raw_notes)

    return ReviewPayload(
        verdict=verdict,
        does_what_was_asked=does_what_was_asked,
        code_quality=code_quality,
        findings=findings,
        notes="\n".join(notes_parts),
    )


def _parse_review_report_md(raw_text: str) -> ReviewPayload:
    findings: list[ReviewFinding] = []
    for line in raw_text.splitlines():
        match = _REVIEW_BULLET_RE.match(line)
        if not match:
            continue
        severity = match.group(1).lower()
        body = match.group(2).strip()
        evidence = ""
        ev_match = _BACKTICK_EVIDENCE_RE.search(body)
        if ev_match:
            evidence = ev_match.group(1).strip()
            body = body[: ev_match.start()].strip()
        if body:
            findings.append(ReviewFinding(severity=severity, text=body, evidence=evidence))

    has_blocking = any(f.severity == "blocking" for f in findings)
    verdict = "reject" if has_blocking else "approve"
    notes = ""
    if not findings:
        notes = raw_text.strip()[:_OUTPUT_TAIL_MAX_CHARS]
    return ReviewPayload(verdict=verdict, findings=findings, notes=notes)


def _parse_patch_files(patch_text: str) -> list[DiffFile]:
    files: list[DiffFile] = []
    cur_path: str | None = None
    cur_old_path: str | None = None
    cur_status = "modified"
    adds = 0
    dels = 0

    def _flush() -> None:
        if cur_path:
            files.append(
                DiffFile(
                    path=cur_path,
                    status=cur_status,
                    old_path=cur_old_path,
                    additions=adds,
                    deletions=dels,
                )
            )

    for line in patch_text.splitlines():
        if line.startswith("diff --git "):
            _flush()
            m = _DIFF_GIT_RE.match(line)
            cur_old_path = None
            cur_path = m.group(2) if m else None
            cur_status = "modified"
            adds = 0
            dels = 0
        elif line.startswith("new file mode"):
            cur_status = "added"
        elif line.startswith("deleted file mode"):
            cur_status = "deleted"
        elif line.startswith("rename from "):
            cur_status = "renamed"
            cur_old_path = line[len("rename from ") :].strip()
        elif line.startswith("rename to "):
            cur_status = "renamed"
            cur_path = line[len("rename to ") :].strip()
        elif line.startswith("+") and not line.startswith("+++ "):
            adds += 1
        elif line.startswith("-") and not line.startswith("--- "):
            dels += 1

    _flush()
    return files


def _parse_optional_hold_reason(raw: Any) -> HoldReason | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    cleaned = raw.strip().lower()
    for reason in HoldReason:
        if cleaned == reason.value:
            return reason
    return None


def _parse_optional_quote(raw: Any) -> Quote | None:
    if not isinstance(raw, dict):
        return None
    source = raw.get("source")
    text = raw.get("text")
    if not isinstance(source, str) or not isinstance(text, str) or not text.strip():
        return None
    try:
        return Quote(source=QuoteSource(source.strip().lower()), text=text)
    except ValueError:
        return None


def _is_non_gate_hold_reason(reason: str) -> bool:
    lowered = reason.strip().lower()
    return any(marker in lowered for marker in _NON_GATE_NOT_MERGED_SUBSTRINGS)


@dataclass
class _JobFoldState:
    job_id: str
    prompt: str = ""
    repo: str = ""
    last_ts_ms: int | None = None
    review_from_verdict_json: bool = False
    review: ReviewPayload = field(default_factory=ReviewPayload)
    verify: VerifyPayload | None = None
    verify_from_structured_event: bool = False
    diff_files: list[DiffFile] = field(default_factory=list)
    sensitive_files: list[str] = field(default_factory=list)
    patch_summary: str = ""
    choices: list[ChoiceItem] = field(default_factory=list)
    step1_notes: list[str] = field(default_factory=list)
    ci_status: str = "passed"
    saw_hold: bool = False
    saw_merge: bool = False
    saw_override: bool = False
    saw_revert: bool = False
    explicit_outcome: OutcomeKind | None = None
    expected_reason: HoldReason | None = None
    expected_quote: Quote | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_sensitive_file(self, path: str) -> None:
        cleaned = path.strip()
        if cleaned and cleaned not in self.sensitive_files:
            self.sensitive_files.append(cleaned)

    def resolve_outcome(self) -> OutcomeKind:
        if self.saw_revert:
            return OutcomeKind.MERGED_REVERTED
        if self.explicit_outcome is not None:
            return self.explicit_outcome
        if self.saw_override:
            return OutcomeKind.HELD_OVERRIDDEN
        if self.saw_merge and self.saw_hold:
            return OutcomeKind.HELD_FIXED
        if self.saw_merge:
            return OutcomeKind.MERGED_GOOD
        return OutcomeKind.UNLABELED


def _apply_event(
    state: _JobFoldState,
    kind: str,
    payload: dict[str, Any],
    ts_ms: int,
    artifacts_dir: Path | None,
) -> None:
    state.last_ts_ms = ts_ms

    # Explicitly ignore author handoff events (never ingest author prose into CheckRequest).
    if kind == "handoff-written" or "handoff" in kind:
        return

    if kind == "job-submitted":
        prompt = str(payload.get("prompt", "")).strip()
        follow_up = payload.get("follow_up")
        if isinstance(follow_up, dict):
            reply = str(follow_up.get("reply", "")).strip()
            if reply and reply not in prompt:
                prompt = f"{prompt}\n\nFollow-up: {reply}" if prompt else reply
        if prompt:
            state.prompt = prompt
        repo = payload.get("repo")
        if isinstance(repo, str) and repo.strip():
            state.repo = repo.strip()
        return

    if kind == "artifact-recorded":
        art_kind = str(payload.get("kind", "")).strip().lower()
        art_path = payload.get("path")
        if "handoff" in art_kind:
            return

        art_path_str = art_path if isinstance(art_path, str) else None
        if art_kind == "review-verdict":
            raw = _safe_read_artifact(artifacts_dir, art_path_str)
            if raw is not None:
                parsed = _parse_review_verdict_json(raw)
                if parsed is not None:
                    state.review = parsed
                    state.review_from_verdict_json = True
        elif art_kind == "review-report" and not state.review_from_verdict_json:
            raw = _safe_read_artifact(artifacts_dir, art_path_str)
            if raw is not None:
                state.review = _parse_review_report_md(raw)
        elif art_kind == "ci-failure":
            state.ci_status = "failed"
            if not state.verify_from_structured_event:
                raw = _safe_read_artifact(artifacts_dir, art_path_str)
                tail = (raw or "CI failed").strip()[-_OUTPUT_TAIL_MAX_CHARS:]
                state.verify = VerifyPayload(command="ci", exit_code=1, output_tail=tail)
        elif art_kind in {"diff", "patch", "pr-diff"}:
            raw = _safe_read_artifact(artifacts_dir, art_path_str)
            if raw is not None:
                state.patch_summary = raw
                if not state.diff_files:
                    state.diff_files = _parse_patch_files(raw)
        return

    if kind == "verification-recorded":
        command = str(payload.get("command", "")).strip()
        raw_exit = payload.get("exit_code", 0)
        exit_code = int(raw_exit) if isinstance(raw_exit, (int, str)) else 0
        output_tail = str(payload.get("output_tail") or payload.get("output") or "").strip()
        if not output_tail:
            art_path = payload.get("output_path") or payload.get("artifact_path")
            raw = _safe_read_artifact(
                artifacts_dir, art_path if isinstance(art_path, str) else None
            )
            if raw:
                output_tail = raw.strip()[-_OUTPUT_TAIL_MAX_CHARS:]
        state.verify = VerifyPayload(
            command=command,
            exit_code=exit_code,
            output_tail=output_tail[-_OUTPUT_TAIL_MAX_CHARS:],
        )
        state.verify_from_structured_event = True
        state.ci_status = "passed" if exit_code == 0 else "failed"
        return

    if kind == "feedback-recorded":
        topic = str(payload.get("topic") or payload.get("kind") or "feedback").strip()
        chosen = str(
            payload.get("chosen") or payload.get("pick") or payload.get("text") or ""
        ).strip()
        if not chosen:
            return
        raw_alts = payload.get("alternatives") or payload.get("options")
        alternatives = (
            [str(a).strip() for a in raw_alts if str(a).strip()]
            if isinstance(raw_alts, list)
            else []
        )
        reason_parts = [
            str(payload.get(k, "")).strip()
            for k in ("reason", "impact", "evidence")
            if str(payload.get(k, "")).strip()
        ]
        state.choices.append(
            ChoiceItem(
                topic=topic,
                chosen=chosen,
                alternatives=alternatives,
                reason="; ".join(reason_parts),
            )
        )
        return

    if kind == "feedback-dismissed":
        entry = str(payload.get("entry", "")).strip()
        if entry:
            dismissed = state.metadata.setdefault("dismissed_feedback", [])
            if isinstance(dismissed, list):
                dismissed.append(entry)
        return

    if kind in {"diff-recorded", "diff-facts-recorded"}:
        raw_files = payload.get("files")
        if isinstance(raw_files, list):
            parsed_files: list[DiffFile] = []
            for item in raw_files:
                if isinstance(item, dict) and item.get("path"):
                    parsed_files.append(
                        DiffFile(
                            path=str(item["path"]),
                            status=str(item.get("status", "modified")),
                            old_path=str(item["old_path"]) if item.get("old_path") else None,
                            additions=max(0, int(item.get("additions", 0))),
                            deletions=max(0, int(item.get("deletions", 0))),
                        )
                    )
            if parsed_files:
                state.diff_files = parsed_files
        raw_sens = payload.get("sensitive_files")
        if isinstance(raw_sens, list):
            for p in raw_sens:
                if isinstance(p, str):
                    state.add_sensitive_file(p)
        patch = payload.get("patch_summary")
        if isinstance(patch, str) and patch:
            state.patch_summary = patch
        return

    if kind == "sandbox-audit":
        diff_policy = payload.get("diff_policy_result")
        if isinstance(diff_policy, str) and diff_policy.strip():
            state.metadata["diff_policy_result"] = diff_policy.strip()
            if diff_policy.lower().startswith("sensitive:"):
                raw_paths = diff_policy.split(":", 1)[1]
                for p in raw_paths.split(","):
                    state.add_sensitive_file(p)
        pr_url = payload.get("pr_url")
        if isinstance(pr_url, str) and pr_url.strip():
            state.metadata["pr_url"] = pr_url.strip()
        pushed_ref = payload.get("pushed_ref")
        if isinstance(pushed_ref, str) and pushed_ref.strip():
            state.metadata["pushed_ref"] = pushed_ref.strip()
        blocked = payload.get("blocked_requests")
        if isinstance(blocked, list) and blocked:
            state.step1_notes.append(f"blocked_requests={len(blocked)}")
        return

    if kind == "pr-merged":
        state.saw_merge = True
        pr_url = payload.get("pr_url")
        if isinstance(pr_url, str) and pr_url.strip():
            state.metadata["pr_url"] = pr_url.strip()
        return

    if kind == "pr-not-merged":
        reason_text = str(payload.get("reason", "")).strip()
        if reason_text:
            state.metadata["not_merged_reason"] = reason_text
        pr_url = payload.get("pr_url")
        if isinstance(pr_url, str) and pr_url.strip():
            state.metadata["pr_url"] = pr_url.strip()
        if not _is_non_gate_hold_reason(reason_text):
            state.saw_hold = True
        return

    if kind in {"merge-check-held", "merge-check-recorded"}:
        default_dec = "hold" if kind == "merge-check-held" else ""
        decision = str(payload.get("decision", default_dec)).lower()
        if decision == "hold":
            state.saw_hold = True
        parsed_reason = _parse_optional_hold_reason(payload.get("reason"))
        if parsed_reason is not None and state.expected_reason is None:
            state.expected_reason = parsed_reason
        parsed_quote = _parse_optional_quote(payload.get("quote"))
        if parsed_quote is not None and state.expected_quote is None:
            state.expected_quote = parsed_quote
        return

    if kind in _OVERRIDE_EVENT_KINDS:
        state.saw_hold = True
        state.saw_override = True
        note = payload.get("note") or payload.get("reason")
        if isinstance(note, str) and note.strip():
            state.metadata["override_note"] = note.strip()
        return

    if kind == "remote-action":
        action = str(payload.get("action", "")).strip().lower()
        if any(tok in action for tok in ("revert", "undo")):
            state.saw_revert = True
        elif any(tok in action for tok in ("override", "force-merge", "force_merge")):
            state.saw_hold = True
            state.saw_override = True
        return

    if kind in _REVERT_EVENT_KINDS:
        state.saw_revert = True
        revert_url = payload.get("revert_pr_url") or payload.get("pr_url")
        if isinstance(revert_url, str) and revert_url.strip():
            state.metadata["revert_pr_url"] = revert_url.strip()
        parsed_reason = _parse_optional_hold_reason(payload.get("reason"))
        if parsed_reason is not None:
            state.expected_reason = parsed_reason
        parsed_quote = _parse_optional_quote(payload.get("quote"))
        if parsed_quote is not None:
            state.expected_quote = parsed_quote
        return

    if kind in _AUDIT_EVENT_KINDS:
        raw_out = payload.get("outcome") or payload.get("mark") or payload.get("label")
        if isinstance(raw_out, str) and raw_out.strip():
            with contextlib.suppress(ValueError):
                state.explicit_outcome = normalize_outcome(raw_out)
        parsed_reason = _parse_optional_hold_reason(payload.get("reason"))
        if parsed_reason is not None:
            state.expected_reason = parsed_reason
        parsed_quote = _parse_optional_quote(payload.get("quote"))
        if parsed_quote is not None:
            state.expected_quote = parsed_quote
        notes = payload.get("notes")
        if isinstance(notes, str) and notes.strip():
            state.metadata["audit_notes"] = notes.strip()


def _load_jobs_fallback(conn: sqlite3.Connection) -> dict[str, tuple[str, str]]:
    """Read optional `jobs` table strictly read-only for fallback prompt/repo lookup."""
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'jobs'"
    ).fetchone()
    if row is None:
        return {}
    fallback: dict[str, tuple[str, str]] = {}
    for job_row in conn.execute("SELECT id, prompt, repo FROM jobs"):
        fallback[str(job_row["id"])] = (
            str(job_row["prompt"] or ""),
            str(job_row["repo"] or ""),
        )
    return fallback


class PizzaDeliveryAdapter(FeedbackAdapter):
    """Strictly read-only SQLite ledger adapter for `pizza-delivery`."""

    name = "pizza-delivery"

    def __init__(
        self,
        source: str | Path | None = None,
        *,
        artifacts_dir: str | Path | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.db_path = resolve_pizza_delivery_db_path(source, env=env)
        self.artifacts_dir = (
            Path(artifacts_dir).expanduser() if artifacts_dir is not None else self.db_path.parent
        )

    def load_records(self) -> list[FeedbackRecord]:
        conn = _open_readonly_sqlite(self.db_path)
        try:
            jobs_fallback = _load_jobs_fallback(conn)
            states: dict[str, _JobFoldState] = {}
            job_order: list[str] = []

            cursor = conn.execute(
                """
                SELECT job_id, seq, ts_ms, kind, payload
                FROM events
                ORDER BY global_seq ASC
                """
            )
            for row in cursor:
                job_id = str(row["job_id"])
                if not job_id or job_id == "system":
                    continue
                if job_id not in states:
                    states[job_id] = _JobFoldState(job_id=job_id)
                    job_order.append(job_id)
                raw_payload = row["payload"]
                try:
                    parsed = json.loads(raw_payload) if raw_payload else {}
                except (json.JSONDecodeError, ValueError):
                    parsed = {}
                payload = parsed if isinstance(parsed, dict) else {}
                _apply_event(
                    states[job_id],
                    str(row["kind"]),
                    payload,
                    int(row["ts_ms"]),
                    self.artifacts_dir,
                )
        finally:
            conn.close()

        records: list[FeedbackRecord] = []
        for job_id in job_order:
            st = states[job_id]
            if not st.prompt and job_id in jobs_fallback:
                st.prompt, fallback_repo = jobs_fallback[job_id]
                if not st.repo:
                    st.repo = fallback_repo
            if not st.prompt:
                continue

            # Enrich sensitive_files from any parsed diff files (including rename old_path).
            for df in st.diff_files:
                if is_sensitive_path(df.path):
                    st.add_sensitive_file(df.path)
                if df.old_path and is_sensitive_path(df.old_path):
                    st.add_sensitive_file(df.old_path)

            existing_paths = {df.path for df in st.diff_files}
            for sens_path in st.sensitive_files:
                if sens_path not in existing_paths:
                    st.diff_files.append(
                        DiffFile(path=sens_path, status="modified", additions=0, deletions=0)
                    )
                    existing_paths.add(sens_path)

            check_req = CheckRequest(
                schema_version=1,
                source_id=job_id,
                caller="pizza-delivery",
                repo=st.repo,
                request=st.prompt,
                step1_checks=Step1Checks(
                    all_passed=st.ci_status == "passed",
                    ci_status=st.ci_status,
                    reviewed_commit_pinned=True,
                    notes=st.step1_notes,
                ),
                diff=DiffPayload(
                    files=st.diff_files,
                    sensitive_files=st.sensitive_files,
                    patch_summary=st.patch_summary,
                ),
                review=st.review,
                verify=st.verify,
                choices=st.choices,
            )

            records.append(
                FeedbackRecord(
                    schema_version=1,
                    source_id=job_id,
                    caller="pizza-delivery",
                    repo=st.repo,
                    request=check_req,
                    outcome=st.resolve_outcome(),
                    expected_reason=st.expected_reason,
                    expected_quote=st.expected_quote,
                    observed_at=_ms_to_iso(st.last_ts_ms),
                    metadata=st.metadata,
                )
            )

        return records
