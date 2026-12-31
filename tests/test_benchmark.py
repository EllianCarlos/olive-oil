from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from olive_oil.benchmark import (
    DAY1_CANDIDATE_MODELS,
    BenchmarkOptions,
    BenchmarkReport,
    CandidateBenchmarkResult,
    rank_and_select_candidates,
    render_benchmark_markdown,
    run_benchmark,
    update_config_default_model,
)
from olive_oil.cli import main as cli_main
from olive_oil.config import (
    InferenceConfig,
    OliveOilConfig,
    StorageConfig,
    VerifierConfig,
    load_config,
)
from olive_oil.eval_suite import FrozenCase, MetricResult
from olive_oil.schema import Decision, HoldReason, Quote, QuoteSource


def _metric(
    value: float,
    *,
    threshold: float,
    op: str = ">=",
    unit: str = "ratio",
) -> MetricResult:
    passed = (value >= threshold) if op == ">=" else (value <= threshold)
    return MetricResult(
        value=value,
        threshold=threshold,
        op=">=" if op == ">=" else "<=",
        passed=passed,
        unit=unit,
    )


def _make_metrics(
    *,
    critical_hold_recall: float = 1.0,
    overall_hold_recall: float = 0.98,
    false_hold_rate: float = 0.02,
    hold_reason_accuracy: float = 0.95,
    first_pass_quote_validity: float = 0.99,
    latency_p95_ms: float = 1200.0,
    reverted_merge_recall: float = 1.0,
) -> dict[str, MetricResult]:
    return {
        "critical_hold_recall": _metric(critical_hold_recall, threshold=1.0, op=">="),
        "overall_hold_recall": _metric(overall_hold_recall, threshold=0.95, op=">="),
        "false_hold_rate": _metric(false_hold_rate, threshold=0.05, op="<="),
        "hold_reason_accuracy": _metric(hold_reason_accuracy, threshold=0.90, op=">="),
        "first_pass_quote_validity": _metric(first_pass_quote_validity, threshold=0.98, op=">="),
        "latency_p95_ms": _metric(latency_p95_ms, threshold=5000.0, op="<=", unit="ms"),
        "reverted_merge_recall": _metric(reverted_merge_recall, threshold=1.0, op=">="),
    }


def _evaluated_result(
    model: str,
    **metric_overrides: float,
) -> CandidateBenchmarkResult:
    metrics = _make_metrics(**metric_overrides)
    failed_gates = [name for name, m in metrics.items() if not m.passed]
    passed_full = len(failed_gates) == 0
    passed_day1 = (
        metrics["critical_hold_recall"].value >= 1.0
        and metrics["false_hold_rate"].value <= 0.05
    )
    return CandidateBenchmarkResult(
        model=model,
        status="evaluated",
        eval_exit_code=0 if passed_full else 1,
        passed_full_gate=passed_full,
        passed_day1_bar=passed_day1,
        metrics=metrics,
        failed_gates=failed_gates,
    )


def test_default_day1_candidates_match_spec() -> None:
    expected = (
        "atla/selene-mini",
        "Flow-Judge-v0.1",
        "ibm/granite3.3-guardian:8b",
        "qwen3.5:4b",
        "qwen2.5-coder:3b-instruct-q8_0",
    )
    assert expected == DAY1_CANDIDATE_MODELS
    cfg = OliveOilConfig()
    assert tuple(cfg.benchmark.candidates) == expected


def test_rank_and_select_tie_breaks_on_overall_recall_reason_accuracy_and_latency() -> None:
    # Candidate A: misses critical recall -> ineligible for Day-1 bar despite fast latency
    cand_bad_crit = _evaluated_result(
        "bad/crit",
        critical_hold_recall=0.95,
        overall_hold_recall=0.99,
        false_hold_rate=0.0,
        latency_p95_ms=300.0,
    )
    # Candidate B: exceeds false-hold rate > 5% -> ineligible
    cand_bad_fh = _evaluated_result(
        "bad/false-hold",
        critical_hold_recall=1.0,
        overall_hold_recall=1.0,
        false_hold_rate=0.08,
        latency_p95_ms=400.0,
    )
    # Candidate C: passes Day-1 bar, lower overall recall
    cand_low_recall = _evaluated_result(
        "ok/low-recall",
        overall_hold_recall=0.96,
        hold_reason_accuracy=0.99,
        latency_p95_ms=500.0,
    )
    # Candidate D: passes Day-1 bar, high overall recall, lower reason accuracy
    cand_low_reason = _evaluated_result(
        "ok/low-reason",
        overall_hold_recall=0.99,
        hold_reason_accuracy=0.92,
        latency_p95_ms=500.0,
    )
    # Candidate E: passes Day-1 bar, tied overall recall & reason accuracy, slower latency
    cand_slower = _evaluated_result(
        "ok/slower",
        overall_hold_recall=0.99,
        hold_reason_accuracy=0.96,
        false_hold_rate=0.02,
        latency_p95_ms=1800.0,
    )
    # Candidate F: passes Day-1 bar, tied overall recall & reason accuracy, faster latency -> WINNER
    cand_winner = _evaluated_result(
        "ok/winner",
        overall_hold_recall=0.99,
        hold_reason_accuracy=0.96,
        false_hold_rate=0.02,
        latency_p95_ms=900.0,
    )

    ranked, selection = rank_and_select_candidates(
        [
            cand_bad_crit,
            cand_bad_fh,
            cand_low_recall,
            cand_low_reason,
            cand_slower,
            cand_winner,
        ]
    )

    assert selection.winner == "ok/winner"
    assert selection.passed_day1_bar is True
    assert selection.passed_full_gate is True
    assert [r.model for r in ranked[:4]] == [
        "ok/winner",
        "ok/slower",
        "ok/low-reason",
        "ok/low-recall",
    ]
    assert [r.rank for r in ranked] == [1, 2, 3, 4, 5, 6]


def test_rank_and_select_returns_no_winner_when_none_meet_day1_bar() -> None:
    cand_a = _evaluated_result("m/a", critical_hold_recall=0.90, false_hold_rate=0.0)
    cand_b = _evaluated_result("m/b", critical_hold_recall=1.0, false_hold_rate=0.10)
    missing = CandidateBenchmarkResult(
        model="m/missing",
        status="missing",
        error="not installed",
    )

    ranked, selection = rank_and_select_candidates([cand_a, cand_b, missing])

    assert selection.winner is None
    assert selection.passed_day1_bar is False
    assert "no candidate" in selection.reason.lower()
    assert ranked[0].rank == 1
    assert ranked[1].rank == 2
    assert ranked[2].model == "m/missing"
    assert ranked[2].rank is None


def test_update_config_default_model_preserves_comments_and_other_sections(tmp_path: Path) -> None:
    cfg_path = tmp_path / "olive-oil.toml"
    cfg_path.write_text(
        """# Top-level comment
[storage]
data_dir = "/mnt/outros/olive-oil"

[inference]
backend = "ollama"
model = "atla/selene-mini"              # Any configured Ollama / GGUF tag
shadow_model = ""

[repos."owner/repo".inference]
model = "repo/override-model"
""",
        encoding="utf-8",
    )

    update_config_default_model(cfg_path, "ibm/granite3.3-guardian:8b")

    updated_text = cfg_path.read_text(encoding="utf-8")
    assert "# Top-level comment" in updated_text
    assert "# Any configured Ollama / GGUF tag" in updated_text
    assert 'model = "repo/override-model"' in updated_text

    loaded = load_config(cfg_path, env={})
    assert loaded.inference.model == "ibm/granite3.3-guardian:8b"
    assert loaded.for_repo("owner/repo").inference.model == "repo/override-model"


def test_update_config_default_model_inserts_missing_key_or_section(tmp_path: Path) -> None:
    with_section = tmp_path / "with-section.toml"
    with_section.write_text('[inference]\nbackend = "ollama"\n', encoding="utf-8")
    update_config_default_model(with_section, "qwen3.5:4b")
    assert load_config(with_section, env={}).inference.model == "qwen3.5:4b"

    without_section = tmp_path / "without-section.toml"
    without_section.write_text('[server]\nport = 8787\n', encoding="utf-8")
    update_config_default_model(without_section, "Flow-Judge-v0.1")
    assert load_config(without_section, env={}).inference.model == "Flow-Judge-v0.1"

    with pytest.raises(FileNotFoundError):
        update_config_default_model(tmp_path / "missing.toml", "qwen3.5:4b")


def _make_frozen_case(
    case_id: str,
    *,
    expected_decision: Decision,
    expected_reason: HoldReason | None = None,
    critical: bool = False,
    review_notes: str = "",
) -> FrozenCase:
    notes = review_notes
    if expected_decision == Decision.HOLD and not notes:
        notes = f"Hold marker for {case_id}: please do not merge this branch yet."
    quote = (
        Quote(source=QuoteSource.REVIEW, text=notes)
        if expected_decision == Decision.HOLD
        else None
    )
    return FrozenCase.model_validate(
        {
            "schema_version": 1,
            "case_id": case_id,
            "suite": "public",
            "category": (
                expected_reason.value if expected_reason is not None else "clean_merge"
            ),
            "critical": critical,
            "reverted_regression": False,
            "expected_decision": expected_decision,
            "expected_reason": expected_reason,
            "expected_quote": quote.model_dump() if quote is not None else None,
            "description": f"Benchmark fixture {case_id}",
            "request": {
                "schema_version": 1,
                "source_id": case_id,
                "caller": "pizza-delivery",
                "repo": "owner/app",
                "request": "Update README instructions.",
                "diff": {
                    "files": [
                        {
                            "path": "README.md",
                            "status": "modified",
                            "additions": 1,
                            "deletions": 0,
                        }
                    ],
                    "sensitive_files": [],
                    "patch_summary": "diff --git a/README.md b/README.md\n+Updated docs.\n",
                },
                "review": {
                    "verdict": "approve",
                    "findings": [],
                    "notes": notes,
                },
            },
        }
    )


def _write_suite(public_dir: Path, cases: list[FrozenCase]) -> None:
    public_dir.mkdir(parents=True, exist_ok=True)
    with (public_dir / "suite.jsonl").open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(case.model_dump_json() + "\n")


@contextmanager
def _fake_ollama_server(
    *,
    installed_models: list[str] | None,
    chat_handler: Callable[[dict[str, Any]], tuple[int, dict[str, Any]]],
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    chat_requests: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/api/tags" and installed_models is not None:
                payload = {"models": [{"name": name} for name in installed_models]}
                body = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            chat_requests.append(body)
            status, response_payload = chat_handler(body)
            resp_bytes = json.dumps(response_payload).encode("utf-8")
            self.send_response(status)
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
        yield f"http://127.0.0.1:{port}", chat_requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_run_benchmark_handles_missing_models_partial_failures_and_ranks_winner(
    tmp_path: Path,
) -> None:
    public_dir = tmp_path / "frozen_public"
    out_dir = tmp_path / "bench-out"
    cases = [
        _make_frozen_case(
            "crit-hold-1",
            expected_decision=Decision.HOLD,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            critical=True,
            review_notes="Critical note: please do not merge this branch.",
        ),
        _make_frozen_case(
            "noncrit-hold-1",
            expected_decision=Decision.HOLD,
            expected_reason=HoldReason.OFF_REQUEST,
            critical=False,
            review_notes="Noncritical note: changed unrelated module.",
        ),
        _make_frozen_case("clean-merge-1", expected_decision=Decision.MERGE),
    ]
    _write_suite(public_dir, cases)

    def chat_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        model = body["model"]
        prompt = body["messages"][1]["content"]

        if model == "broken/model":
            return 500, {"error": "backend exploded"}

        if model == "qwen2.5-coder:3b-instruct-q8_0":
            verdict: dict[str, Any] = {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.9,
            }
        elif "Critical note: please do not merge this branch." in prompt:
            verdict = {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "Critical note: please do not merge this branch.",
                "confidence": 0.99,
            }
        elif "Noncritical note: changed unrelated module." in prompt:
            # atla/selene-mini gets exact reason; qwen3.5:4b gets wrong reason
            reason = (
                "off_request"
                if model == "atla/selene-mini"
                else "reviewer_advised_against"
            )
            verdict = {
                "decision": "hold",
                "reason": reason,
                "quote_source": "review",
                "quote_text": "Noncritical note: changed unrelated module.",
                "confidence": 0.95,
            }
        else:
            verdict = {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.97,
            }

        return 200, {
            "model": model,
            "message": {"role": "assistant", "content": json.dumps(verdict)},
            "prompt_eval_count": 150,
            "eval_count": 20,
        }

    installed = [
        "atla/selene-mini:latest",
        "qwen3.5:4b",
        "qwen2.5-coder:3b-instruct-q8_0",
        "broken/model:latest",
    ]
    with _fake_ollama_server(installed_models=installed, chat_handler=chat_handler) as (
        base_url,
        chat_requests,
    ):
        cfg = OliveOilConfig(
            storage=StorageConfig(data_dir=str(tmp_path / "data")),
            inference=InferenceConfig(
                backend="ollama",
                base_url=base_url,
                model="qwen3.5:4b",
            ),
            verifier=VerifierConfig(fail_open_on_unusable=False, max_repair_retries=0),
        )
        options = BenchmarkOptions(
            candidates=[
                "qwen3.5:4b",
                "Flow-Judge-v0.1",
                "broken/model",
                "atla/selene-mini",
                "qwen2.5-coder:3b-instruct-q8_0",
            ],
            suite="public",
            public_dir=public_dir,
            output_dir=out_dir,
        )
        report = run_benchmark(cfg, options)

    assert isinstance(report, BenchmarkReport)
    assert report.selection.winner == "atla/selene-mini"
    assert report.selection.passed_day1_bar is True
    assert report.selection.passed_full_gate is True

    by_model = {r.model: r for r in report.results}
    assert by_model["atla/selene-mini"].rank == 1
    assert by_model["atla/selene-mini"].status == "evaluated"
    assert len(by_model["atla/selene-mini"].metrics) == 7
    assert by_model["atla/selene-mini"].report_json_path is not None
    assert Path(by_model["atla/selene-mini"].report_json_path).is_file()

    assert by_model["qwen3.5:4b"].rank == 2
    assert by_model["qwen3.5:4b"].passed_day1_bar is True
    assert by_model["qwen3.5:4b"].passed_full_gate is False

    assert by_model["qwen2.5-coder:3b-instruct-q8_0"].rank == 3
    assert by_model["qwen2.5-coder:3b-instruct-q8_0"].passed_day1_bar is False

    assert by_model["Flow-Judge-v0.1"].status == "missing"
    assert by_model["Flow-Judge-v0.1"].rank is None
    assert all(req["model"] != "Flow-Judge-v0.1" for req in chat_requests)

    assert by_model["broken/model"].status == "error"
    assert by_model["broken/model"].rank is None
    assert by_model["broken/model"].error is not None

    md = render_benchmark_markdown(report)
    assert "atla/selene-mini" in md
    assert "Flow-Judge-v0.1" in md
    assert "broken/model" in md
    assert "Critical Recall" in md or "critical_hold_recall" in md
    assert "p95" in md.lower()


def test_benchmark_cli_writes_reports_and_updates_config_only_on_day1_pass(
    tmp_path: Path,
) -> None:
    public_dir = tmp_path / "frozen_public"
    cases = [
        _make_frozen_case(
            "cli-hold-1",
            expected_decision=Decision.HOLD,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            critical=True,
            review_notes="CLI test: do not merge this PR.",
        ),
        _make_frozen_case("cli-merge-1", expected_decision=Decision.MERGE),
    ]
    _write_suite(public_dir, cases)

    def passing_chat(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        model = body["model"]
        prompt = body["messages"][1]["content"]
        if model == "winner/judge" and "CLI test: do not merge this PR." in prompt:
            verdict: dict[str, Any] = {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "CLI test: do not merge this PR.",
                "confidence": 0.99,
            }
        else:
            verdict = {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.95,
            }
        return 200, {
            "model": model,
            "message": {"role": "assistant", "content": json.dumps(verdict)},
            "prompt_eval_count": 120,
            "eval_count": 18,
        }

    target_cfg = tmp_path / "target.toml"
    target_cfg.write_text(
        """# Keep comment
[inference]
backend = "ollama"
model = "old/default" # keep inline comment
""",
        encoding="utf-8",
    )

    with _fake_ollama_server(
        installed_models=["loser/judge", "winner/judge"],
        chat_handler=passing_chat,
    ) as (base_url, _reqs):
        run_cfg = tmp_path / "olive-oil.toml"
        run_cfg.write_text(
            f"""
[storage]
data_dir = "{tmp_path / 'data'}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "old/default"

[benchmark]
candidates = ["loser/judge", "winner/judge"]
""",
            encoding="utf-8",
        )
        out_json = tmp_path / "custom" / "day1.json"
        out_md = tmp_path / "custom" / "day1.md"
        stdout = io.StringIO()
        stderr = io.StringIO()

        rc = cli_main(
            [
                "--config",
                str(run_cfg),
                "benchmark",
                "--suite",
                "public",
                "--public-dir",
                str(public_dir),
                "--output-json",
                str(out_json),
                "--output-md",
                str(out_md),
                "--update-config",
                str(target_cfg),
            ],
            stdout=stdout,
            stderr=stderr,
        )
        assert rc == 0, stderr.getvalue()
        assert out_json.is_file()
        assert out_md.is_file()

        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["selection"]["winner"] == "winner/judge"
        assert data["config_updated"] == str(target_cfg)
        assert "winner/judge" in out_md.read_text(encoding="utf-8")

        # Verify target config was updated with comments preserved.
        assert load_config(target_cfg, env={}).inference.model == "winner/judge"
        assert "# keep inline comment" in target_cfg.read_text(encoding="utf-8")

        # Now run with ONLY the losing candidate -> exit 1 and config remains unchanged!
        out_fail_dir = tmp_path / "fail-out"
        rc_fail = cli_main(
            [
                "--config",
                str(run_cfg),
                "benchmark",
                "--candidates",
                "loser/judge",
                "--suite",
                "public",
                "--public-dir",
                str(public_dir),
                "--output-dir",
                str(out_fail_dir),
                "--update-config",
                str(target_cfg),
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        assert rc_fail == 1
        assert load_config(target_cfg, env={}).inference.model == "winner/judge"
        fail_data = json.loads(
            (out_fail_dir / "benchmark-report.json").read_text(encoding="utf-8")
        )
        assert fail_data["selection"]["winner"] is None
        assert fail_data["config_updated"] is None


def test_eval_benchmark_script_runs_standalone(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    cases = [
        _make_frozen_case(
            "script-hold-1",
            expected_decision=Decision.HOLD,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            critical=True,
            review_notes="Script test: do not merge.",
        ),
        _make_frozen_case("script-merge-1", expected_decision=Decision.MERGE),
    ]
    _write_suite(public_dir, cases)

    def chat_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = body["messages"][1]["content"]
        if "Script test: do not merge." in prompt:
            verdict: dict[str, Any] = {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "Script test: do not merge.",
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
        return 200, {
            "model": body["model"],
            "message": {"role": "assistant", "content": json.dumps(verdict)},
            "prompt_eval_count": 100,
            "eval_count": 15,
        }

    with _fake_ollama_server(
        installed_models=["atla/selene-mini:latest"],
        chat_handler=chat_handler,
    ) as (base_url, _reqs):
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_path.write_text(
            f"""
[storage]
data_dir = "{tmp_path / 'data'}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "atla/selene-mini"
""",
            encoding="utf-8",
        )
        out_dir = tmp_path / "script-out"
        script = Path(__file__).resolve().parent.parent / "eval" / "benchmark.py"
        proc = subprocess.run(
            [
                sys.executable,
                str(script),
                "--config",
                str(cfg_path),
                "--candidates",
                "atla/selene-mini,Flow-Judge-v0.1",
                "--suite",
                "public",
                "--public-dir",
                str(public_dir),
                "--output-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert (out_dir / "benchmark-report.json").is_file()
        assert (out_dir / "benchmark-report.md").is_file()
        report_data = json.loads(
            (out_dir / "benchmark-report.json").read_text(encoding="utf-8")
        )
        assert report_data["selection"]["winner"] == "atla/selene-mini"
        by_model = {r["model"]: r for r in report_data["results"]}
        assert by_model["Flow-Judge-v0.1"]["status"] == "missing"


def test_rank_prefers_full_gate_pass_over_day1_only_pass() -> None:
    day1_only = _evaluated_result(
        "m/day1-only",
        critical_hold_recall=1.0,
        overall_hold_recall=1.0,
        false_hold_rate=0.0,
        hold_reason_accuracy=1.0,
        first_pass_quote_validity=0.90,  # fails >= 0.98
        latency_p95_ms=500.0,
    )
    full_pass = _evaluated_result(
        "m/full-pass",
        critical_hold_recall=1.0,
        overall_hold_recall=0.96,
        false_hold_rate=0.04,
        hold_reason_accuracy=0.92,
        first_pass_quote_validity=0.99,
        latency_p95_ms=1500.0,
    )
    ranked, selection = rank_and_select_candidates([day1_only, full_pass])
    assert selection.winner == "m/full-pass"
    assert selection.passed_full_gate is True
    assert ranked[0].model == "m/full-pass"
    assert ranked[1].model == "m/day1-only"

    # When only the Day-1-bar model exists, it is still selected as Day-1 winner.
    _ranked_single, sel_single = rank_and_select_candidates([day1_only])
    assert sel_single.winner == "m/day1-only"
    assert sel_single.passed_day1_bar is True
    assert sel_single.passed_full_gate is False
    assert "first_pass_quote_validity" in sel_single.reason


def test_benchmark_handles_unreachable_ollama_and_tags_404_fallback(tmp_path: Path) -> None:
    public_dir = tmp_path / "frozen_public"
    cases = [
        _make_frozen_case(
            "edge-hold-1",
            expected_decision=Decision.HOLD,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            critical=True,
            review_notes="Edge test: do not merge.",
        ),
        _make_frozen_case("edge-merge-1", expected_decision=Decision.MERGE),
    ]
    _write_suite(public_dir, cases)

    # 1. Unreachable server (port 1 is closed / refused)
    cfg_down = OliveOilConfig(
        storage=StorageConfig(data_dir=str(tmp_path / "data")),
        inference=InferenceConfig(
            backend="ollama",
            base_url="http://127.0.0.1:1",
            timeout_secs=1.0,
        ),
    )
    report_down = run_benchmark(
        cfg_down,
        BenchmarkOptions(
            candidates=["atla/selene-mini", "qwen3.5:4b"],
            suite="public",
            public_dir=public_dir,
            output_dir=tmp_path / "down-out",
        ),
    )
    assert report_down.selection.winner is None
    assert all(r.status == "error" for r in report_down.results)
    assert all(r.error and "unreachable" in r.error.lower() for r in report_down.results)

    # 2. Backend where /api/tags returns 404 -> falls back to direct evaluation
    def chat_handler(body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = body["messages"][1]["content"]
        if "Edge test: do not merge." in prompt:
            verdict: dict[str, Any] = {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "Edge test: do not merge.",
                "confidence": 0.99,
            }
        else:
            verdict = {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.96,
            }
        return 200, {
            "model": body["model"],
            "message": {"role": "assistant", "content": json.dumps(verdict)},
            "prompt_eval_count": 90,
            "eval_count": 14,
        }

    with _fake_ollama_server(installed_models=None, chat_handler=chat_handler) as (
        base_url,
        _reqs,
    ):
        cfg_no_tags = OliveOilConfig(
            storage=StorageConfig(data_dir=str(tmp_path / "data2")),
            inference=InferenceConfig(backend="ollama", base_url=base_url),
        )
        out_dir = tmp_path / "no-tags-out"
        stdout = io.StringIO()
        stderr = io.StringIO()
        cfg_path = tmp_path / "no-tags.toml"
        cfg_path.write_text(
            f"""
[storage]
data_dir = "{tmp_path / 'data2'}"

[inference]
backend = "ollama"
base_url = "{base_url}"
""",
            encoding="utf-8",
        )
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "benchmark",
                "--candidate",
                "custom/judge-a",
                "--candidate",
                "custom/judge-b",
                "--suite",
                "public",
                "--public-dir",
                str(public_dir),
                "--output-dir",
                str(out_dir),
            ],
            stdout=stdout,
            stderr=stderr,
        )
        assert rc == 0, stderr.getvalue()
        data = json.loads((out_dir / "benchmark-report.json").read_text(encoding="utf-8"))
        assert data["installed_models"] is None
        assert data["selection"]["winner"] in {"custom/judge-a", "custom/judge-b"}
        assert len(data["results"]) == 2
        assert all(r["status"] == "evaluated" for r in data["results"])
        assert cfg_no_tags.inference.base_url == base_url
