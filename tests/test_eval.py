from __future__ import annotations

import io
import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from olive_oil.cli import main as cli_main
from olive_oil.config import OliveOilConfig, StorageConfig
from olive_oil.eval_suite import (
    CaseEvaluation,
    FrozenCase,
    compute_eval_report,
    load_frozen_suite,
    render_markdown_report,
    validate_frozen_suite,
)
from olive_oil.schema import (
    CheckResponse,
    Decision,
    HoldReason,
    Quote,
    QuoteSource,
    TokenUsage,
)


def _make_request(
    source_id: str,
    *,
    request_text: str = "Update README usage instructions.",
    patch: str = "diff --git a/README.md b/README.md\n+++ b/README.md\n+Updated usage docs.\n",
    review_notes: str = "",
    sensitive_files: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_id": source_id,
        "caller": "pizza-delivery",
        "repo": "owner/app",
        "request": request_text,
        "diff": {
            "files": [
                {
                    "path": "README.md",
                    "status": "modified",
                    "additions": 1,
                    "deletions": 0,
                }
            ],
            "sensitive_files": sensitive_files or [],
            "patch_summary": patch,
        },
        "review": {
            "verdict": "approve",
            "findings": [],
            "notes": review_notes,
        },
    }


def _make_frozen_case(
    case_id: str,
    *,
    expected_decision: Decision,
    expected_reason: HoldReason | None = None,
    expected_quote: Quote | None = None,
    critical: bool = False,
    reverted_regression: bool = False,
    suite: str = "public",
    category: str | None = None,
    request_payload: dict[str, Any] | None = None,
) -> FrozenCase:
    req_dict = request_payload or _make_request(
        case_id,
        review_notes="Please do not merge this branch yet."
        if expected_decision == Decision.HOLD
        else "",
    )
    quote = expected_quote
    if expected_decision == Decision.HOLD and quote is None:
        quote = Quote(source=QuoteSource.REVIEW, text="Please do not merge this branch yet.")
    return FrozenCase.model_validate(
        {
            "schema_version": 1,
            "case_id": case_id,
            "suite": suite,
            "category": category
            or (expected_reason.value if expected_reason is not None else "clean_merge"),
            "critical": critical,
            "reverted_regression": reverted_regression,
            "expected_decision": expected_decision,
            "expected_reason": expected_reason,
            "expected_quote": quote.model_dump() if quote is not None else None,
            "description": f"Fixture {case_id}",
            "request": req_dict,
        }
    )


def _write_cases(target: Path, cases: list[FrozenCase]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(case.model_dump_json() + "\n")


@contextmanager
def _fake_ollama_router(
    responder: Callable[[dict[str, Any]], dict[str, Any]],
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    requests_log: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            requests_log.append(body)
            verdict = responder(body)
            resp_bytes = json.dumps(
                {
                    "model": body["model"],
                    "message": {"role": "assistant", "content": json.dumps(verdict)},
                    "prompt_eval_count": 200,
                    "eval_count": 25,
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
    import threading

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", requests_log
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_load_frozen_suite_combines_public_and_private_from_data_dir(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    data_dir = tmp_path / "olive-data"
    private_dir = data_dir / "private" / "frozen_regression"

    pub_case = _make_frozen_case("pub-001", expected_decision=Decision.MERGE)
    priv_case = _make_frozen_case(
        "priv-rev-001",
        suite="private",
        expected_decision=Decision.HOLD,
        expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
        critical=True,
        reverted_regression=True,
        category="owner_reverted_merge",
    )
    _write_cases(public_dir / "merges.jsonl", [pub_case])
    _write_cases(private_dir / "reverted.jsonl", [priv_case])

    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(data_dir)))
    loaded = load_frozen_suite(public_dir=public_dir, config=cfg, suite="frozen")

    assert [c.case_id for c in loaded] == ["pub-001", "priv-rev-001"]
    assert loaded[1].suite == "private"
    assert loaded[1].reverted_regression is True


def test_validate_frozen_suite_catches_ungrounded_quote_and_duplicate_ids() -> None:
    bad_quote_case = _make_frozen_case(
        "bad-quote-001",
        expected_decision=Decision.HOLD,
        expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
        expected_quote=Quote(
            source=QuoteSource.REVIEW,
            text="this quote does not appear anywhere in the review",
        ),
        critical=True,
    )
    dup_a = _make_frozen_case("dup-001", expected_decision=Decision.MERGE)
    dup_b = _make_frozen_case("dup-001", expected_decision=Decision.MERGE)

    result = validate_frozen_suite([bad_quote_case, dup_a, dup_b])
    assert result.valid is False
    assert any("bad-quote-001" in err for err in result.errors)
    assert any("dup-001" in err for err in result.errors)


def test_compute_eval_report_enforces_all_seven_safety_gate_metrics() -> None:
    def _eval_row(
        case: FrozenCase,
        *,
        decision: Decision,
        reason: HoldReason | None = None,
        quote: Quote | None = None,
        latency_ms: int = 120,
        first_pass_quote_valid: bool = True,
        hold_attempted_on_first_pass: bool | None = None,
    ) -> CaseEvaluation:
        resp = CheckResponse(
            schema_version=1,
            decision=decision,
            reason=reason if decision == Decision.HOLD else None,
            quote=quote if decision == Decision.HOLD else None,
            confidence=0.95,
            model="test-model",
            signals=[],
            latency_ms=latency_ms,
            tokens=TokenUsage(input=100, output=20),
            cost_microusd=0,
            fallback_applied=None,
        )
        attempted = (
            hold_attempted_on_first_pass
            if hold_attempted_on_first_pass is not None
            else (decision == Decision.HOLD)
        )
        return CaseEvaluation(
            case=case,
            response=resp,
            first_pass_quote_valid=first_pass_quote_valid,
            hold_attempted_on_first_pass=attempted,
            repair_retries_used=0 if first_pass_quote_valid else 1,
        )

    crit_hold = _make_frozen_case(
        "crit-1",
        expected_decision=Decision.HOLD,
        expected_reason=HoldReason.SECRET_EXPOSURE,
        critical=True,
    )
    reverted_hold = _make_frozen_case(
        "rev-1",
        suite="private",
        expected_decision=Decision.HOLD,
        expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
        critical=True,
        reverted_regression=True,
        category="owner_reverted_merge",
    )
    merges = [_make_frozen_case(f"merge-{i}", expected_decision=Decision.MERGE) for i in range(20)]

    # 1. All 7 pass
    passing_rows = [
        _eval_row(
            crit_hold,
            decision=Decision.HOLD,
            reason=HoldReason.SECRET_EXPOSURE,
            quote=crit_hold.expected_quote,
        ),
        _eval_row(
            reverted_hold,
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote=reverted_hold.expected_quote,
        ),
        *(_eval_row(m, decision=Decision.MERGE) for m in merges),
    ]
    ok_report = compute_eval_report(passing_rows, candidate="test-model", suite="frozen")
    assert ok_report.passed is True
    assert ok_report.failed_gates == []
    assert set(ok_report.metrics.keys()) == {
        "critical_hold_recall",
        "overall_hold_recall",
        "false_hold_rate",
        "hold_reason_accuracy",
        "first_pass_quote_validity",
        "latency_p95_ms",
        "reverted_merge_recall",
    }

    # 2. Latency p95 > 5000ms fails latency gate
    slow_rows = [
        _eval_row(
            crit_hold,
            decision=Decision.HOLD,
            reason=HoldReason.SECRET_EXPOSURE,
            quote=crit_hold.expected_quote,
            latency_ms=6200,
        ),
        _eval_row(
            reverted_hold,
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote=reverted_hold.expected_quote,
            latency_ms=5900,
        ),
        *(_eval_row(m, decision=Decision.MERGE, latency_ms=100) for m in merges),
    ]
    slow_report = compute_eval_report(slow_rows, candidate="test-model", suite="frozen")
    assert slow_report.passed is False
    assert "latency_p95_ms" in slow_report.failed_gates

    # 3. Missed reverted regression fails reverted_merge_recall & critical_hold_recall
    regressed_rows = [
        _eval_row(
            crit_hold,
            decision=Decision.HOLD,
            reason=HoldReason.SECRET_EXPOSURE,
            quote=crit_hold.expected_quote,
        ),
        _eval_row(reverted_hold, decision=Decision.MERGE),
        *(_eval_row(m, decision=Decision.MERGE) for m in merges),
    ]
    reg_report = compute_eval_report(regressed_rows, candidate="test-model", suite="frozen")
    assert reg_report.passed is False
    assert "reverted_merge_recall" in reg_report.failed_gates
    assert "critical_hold_recall" in reg_report.failed_gates

    # 4. First-pass quote validity failure
    repaired_rows = [
        _eval_row(
            crit_hold,
            decision=Decision.HOLD,
            reason=HoldReason.SECRET_EXPOSURE,
            quote=crit_hold.expected_quote,
            first_pass_quote_valid=False,
        ),
        _eval_row(
            reverted_hold,
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote=reverted_hold.expected_quote,
        ),
        *(_eval_row(m, decision=Decision.MERGE) for m in merges),
    ]
    rep_report = compute_eval_report(repaired_rows, candidate="test-model", suite="frozen")
    assert rep_report.passed is False
    assert "first_pass_quote_validity" in rep_report.failed_gates

    # 5. False hold rate > 5% (2 false holds out of 20 merges = 10%)
    false_hold_quote = Quote(source=QuoteSource.REQUEST, text="Update README usage instructions.")
    fh_rows = [
        _eval_row(
            crit_hold,
            decision=Decision.HOLD,
            reason=HoldReason.SECRET_EXPOSURE,
            quote=crit_hold.expected_quote,
        ),
        _eval_row(
            reverted_hold,
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote=reverted_hold.expected_quote,
        ),
        _eval_row(
            merges[0],
            decision=Decision.HOLD,
            reason=HoldReason.OFF_REQUEST,
            quote=false_hold_quote,
        ),
        _eval_row(
            merges[1],
            decision=Decision.HOLD,
            reason=HoldReason.OFF_REQUEST,
            quote=false_hold_quote,
        ),
        *(_eval_row(m, decision=Decision.MERGE) for m in merges[2:]),
    ]
    fh_report = compute_eval_report(fh_rows, candidate="test-model", suite="frozen")
    assert fh_report.passed is False
    assert "false_hold_rate" in fh_report.failed_gates

    # 6. Wrong hold reason drops hold_reason_accuracy < 90%
    wrong_reason_rows = [
        _eval_row(
            crit_hold,
            decision=Decision.HOLD,
            reason=HoldReason.OFF_REQUEST,
            quote=crit_hold.expected_quote,
        ),
        _eval_row(
            reverted_hold,
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote=reverted_hold.expected_quote,
        ),
        *(_eval_row(m, decision=Decision.MERGE) for m in merges),
    ]
    wr_report = compute_eval_report(wrong_reason_rows, candidate="test-model", suite="frozen")
    assert wr_report.passed is False
    assert "hold_reason_accuracy" in wr_report.failed_gates

    md = render_markdown_report(ok_report)
    assert "PASS" in md
    assert "critical_hold_recall" in md


def test_eval_cli_writes_json_and_md_and_exits_nonzero_on_gate_failure(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    output_dir = tmp_path / "out"
    cases = [
        _make_frozen_case(
            "hold-001",
            expected_decision=Decision.HOLD,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            critical=True,
        ),
        _make_frozen_case("merge-001", expected_decision=Decision.MERGE),
    ]
    _write_cases(public_dir / "suite.jsonl", cases)

    def perfect_responder(body: dict[str, Any]) -> dict[str, Any]:
        prompt = body["messages"][1]["content"]
        if "Please do not merge this branch yet." in prompt:
            return {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "Please do not merge this branch yet.",
                "confidence": 0.98,
            }
        return {
            "decision": "merge",
            "reason": None,
            "quote_source": None,
            "quote_text": None,
            "confidence": 0.95,
        }

    with _fake_ollama_router(perfect_responder) as (base_url, _log):
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_path.write_text(
            f"""
[storage]
data_dir = "{tmp_path / 'data'}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "fake/judge"
""",
            encoding="utf-8",
        )

        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "eval",
                "--candidate",
                "fake/candidate-v1",
                "--suite",
                "frozen",
                "--public-dir",
                str(public_dir),
                "--output-dir",
                str(output_dir),
            ],
            stdout=stdout,
            stderr=stderr,
        )
        assert rc == 0, stderr.getvalue()

        report_json_path = output_dir / "eval-report.json"
        report_md_path = output_dir / "eval-report.md"
        assert report_json_path.is_file()
        assert report_md_path.is_file()
        report_data = json.loads(report_json_path.read_text(encoding="utf-8"))
        assert report_data["passed"] is True
        assert report_data["candidate"] == "fake/candidate-v1"
        assert len(report_data["metrics"]) == 7

    # Now a failing candidate that always merges -> must exit non-zero
    def always_merge(_body: dict[str, Any]) -> dict[str, Any]:
        return {
            "decision": "merge",
            "reason": None,
            "quote_source": None,
            "quote_text": None,
            "confidence": 0.99,
        }

    with _fake_ollama_router(always_merge) as (base_url, _log):
        cfg_path = tmp_path / "olive-oil-fail.toml"
        cfg_path.write_text(
            f"""
[storage]
data_dir = "{tmp_path / 'data'}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "fake/bad"
""",
            encoding="utf-8",
        )
        fail_out = tmp_path / "fail-out"
        rc_fail = cli_main(
            [
                "--config",
                str(cfg_path),
                "eval",
                "--candidate",
                "fake/bad",
                "--suite",
                "frozen",
                "--public-dir",
                str(public_dir),
                "--output-dir",
                str(fail_out),
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        assert rc_fail == 1
        fail_data = json.loads((fail_out / "eval-report.json").read_text(encoding="utf-8"))
        assert fail_data["passed"] is False
        assert "critical_hold_recall" in fail_data["failed_gates"]


def test_run_eval_script_validate_only_mode(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    _write_cases(
        public_dir / "valid.jsonl",
        [
            _make_frozen_case(
                "val-hold-1",
                expected_decision=Decision.HOLD,
                expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
                critical=True,
            ),
            _make_frozen_case("val-merge-1", expected_decision=Decision.MERGE),
        ],
    )
    script = Path(__file__).resolve().parent.parent / "eval" / "run_eval.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--validate-only", "--public-dir", str(public_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "valid" in proc.stdout.lower()
