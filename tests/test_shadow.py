from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI

from olive_oil.cli import main as cli_main
from olive_oil.config import OliveOilConfig, load_config
from olive_oil.judge import CheckHandler
from olive_oil.schema import CheckRequest, CheckResponse, Decision, HoldReason, QuoteSource
from olive_oil.server import create_app
from olive_oil.shadow import (
    DisagreementKind,
    RedactedRequestSummary,
    ShadowLogRecord,
    ShadowReport,
    ShadowVerdictSummary,
    format_shadow_report,
    load_shadow_records,
    replay_with_shadow,
    shadow_log_path,
    summarize_shadow_records,
)


def _sample_request(
    *,
    source_id: str = "shadow-001",
    repo: str = "owner/website",
    request_text: str = "Remove the pipeline spec files from this PR.",
    patch_summary: str = "diff --git a/docs/spec.md b/docs/spec.md\n+spec line",
    review_text: str = (
        "The spec artifacts should be omitted from any merge to main "
        "(or the branch should simply not be merged, as no code changes were needed)."
    ),
) -> CheckRequest:
    return CheckRequest.model_validate(
        {
            "schema_version": 1,
            "source_id": source_id,
            "caller": "pizza-delivery",
            "repo": repo,
            "request": request_text,
            "diff": {
                "files": [
                    {
                        "path": "docs/spec.md",
                        "status": "added",
                        "additions": 10,
                        "deletions": 0,
                    }
                ],
                "sensitive_files": [],
                "patch_summary": patch_summary,
            },
            "review": {
                "verdict": "approve",
                "findings": [
                    {
                        "severity": "non-blocking",
                        "text": review_text,
                        "evidence": "docs/spec.md",
                    }
                ],
                "notes": "",
            },
        }
    )


def _mock_ollama_client(
    responses_by_model: dict[str, list[dict[str, Any] | tuple[int, str]]],
) -> tuple[httpx.Client, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    cursors: dict[str, int] = {model: 0 for model in responses_by_model}

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        calls.append(body)
        model = body["model"]
        queue = responses_by_model[model]
        idx = min(cursors[model], len(queue) - 1)
        cursors[model] += 1
        item = queue[idx]
        if isinstance(item, tuple):
            status_code, text = item
            return httpx.Response(status_code, text=text)
        return httpx.Response(
            200,
            json={
                "model": model,
                "message": {"role": "assistant", "content": json.dumps(item)},
                "prompt_eval_count": 120,
                "eval_count": 25,
            },
        )

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_shadow_replay_writes_side_by_side_record_to_shadow_jsonl(tmp_path: Path) -> None:
    active_verdict = {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.88,
    }
    shadow_verdict = {
        "decision": "hold",
        "reason": "reviewer_advised_against",
        "quote_source": "review",
        "quote_text": "the branch should simply not be merged, as no code changes were needed",
        "confidence": 0.94,
    }
    http_client, calls = _mock_ollama_client(
        {
            "active-model": [active_verdict],
            "candidate-model": [shadow_verdict],
        }
    )
    config = OliveOilConfig.model_validate(
        {
            "storage": {"data_dir": str(tmp_path / "data")},
            "inference": {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "active-model",
                "shadow_model": "candidate-model",
            },
        }
    )
    handler = CheckHandler(
        config,
        http_client=http_client,
        shadow_mode="replay",
        shadow_async=False,
    )

    response = handler.check(_sample_request())

    assert response.decision == Decision.MERGE
    assert response.model == "active-model"
    assert [c["model"] for c in calls] == ["active-model", "candidate-model"]

    log_file = shadow_log_path(config)
    assert log_file == tmp_path / "data" / "logs" / "shadow.jsonl"
    assert log_file.is_file()

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = ShadowLogRecord.model_validate_json(lines[0])
    assert record.mode == "replay"
    assert record.source_id == "shadow-001"
    assert record.repo == "owner/website"
    assert record.active.model == "active-model"
    assert record.active.decision == Decision.MERGE
    assert record.active.reason is None
    assert record.active.quote_valid is None
    assert record.shadow.model == "candidate-model"
    assert record.shadow.decision == Decision.HOLD
    assert record.shadow.reason == HoldReason.REVIEWER_ADVISED_AGAINST
    assert record.shadow.quote is not None
    assert record.shadow.quote.source == QuoteSource.REVIEW
    assert record.shadow.quote_valid is True
    assert record.shadow.error is None
    assert record.agreement is False
    assert record.disagreement_kind == "active_merge_shadow_hold"
    assert record.latency_delta_ms == record.shadow.latency_ms - record.active.latency_ms


def test_empty_shadow_model_makes_no_shadow_call_or_log(tmp_path: Path) -> None:
    merge_verdict = {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.92,
    }
    http_client, calls = _mock_ollama_client({"active-model": [merge_verdict]})
    config = OliveOilConfig.model_validate(
        {
            "storage": {"data_dir": str(tmp_path / "data")},
            "inference": {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "active-model",
                "shadow_model": "",
            },
        }
    )
    handler = CheckHandler(config, http_client=http_client, shadow_async=False)

    response = handler.check(_sample_request())

    assert response.decision == Decision.MERGE
    assert [c["model"] for c in calls] == ["active-model"]
    assert not shadow_log_path(config).exists()


def test_shadow_records_invalid_quote_coercion_and_backend_errors_without_failing_active(
    tmp_path: Path,
) -> None:
    active_hold = {
        "decision": "hold",
        "reason": "reviewer_advised_against",
        "quote_source": "review",
        "quote_text": "the branch should simply not be merged, as no code changes were needed",
        "confidence": 0.95,
    }
    bad_shadow_hold = {
        "decision": "hold",
        "reason": "reviewer_advised_against",
        "quote_source": "review",
        "quote_text": "this paraphrased sentence does not exist in review",
        "confidence": 0.91,
    }
    http_client, _calls = _mock_ollama_client(
        {
            "active-model": [active_hold, active_hold],
            "candidate-model": [
                bad_shadow_hold,
                bad_shadow_hold,  # repair retry also fails -> coerced to merge
                (500, '{"error": "model crashed"}'),
                (500, '{"error": "model crashed"}'),
            ],
        }
    )
    config = OliveOilConfig.model_validate(
        {
            "storage": {"data_dir": str(tmp_path / "data")},
            "inference": {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "active-model",
                "shadow_model": "candidate-model",
            },
            "verifier": {
                "max_repair_retries": 1,
                "fail_open_on_unusable": True,
            },
        }
    )
    handler = CheckHandler(config, http_client=http_client, shadow_async=False)

    resp1 = handler.check(_sample_request(source_id="shadow-coerce"))
    resp2 = handler.check(_sample_request(source_id="shadow-err"))

    # Active verdicts remain unaffected holds in both cases.
    assert resp1.decision == Decision.HOLD
    assert resp2.decision == Decision.HOLD

    lines = shadow_log_path(config).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2

    rec1 = ShadowLogRecord.model_validate_json(lines[0])
    assert rec1.source_id == "shadow-coerce"
    assert rec1.active.decision == Decision.HOLD
    assert rec1.active.quote_valid is True
    assert rec1.shadow.decision == Decision.MERGE
    assert rec1.shadow.quote_valid is False
    assert rec1.shadow.fallback_applied == "invalid_hold_coerced_to_merge"
    assert rec1.shadow.error is None
    assert rec1.agreement is False
    assert rec1.disagreement_kind == "active_hold_shadow_merge"

    rec2 = ShadowLogRecord.model_validate_json(lines[1])
    assert rec2.source_id == "shadow-err"
    assert rec2.active.decision == Decision.HOLD
    assert rec2.shadow.decision is None
    assert rec2.shadow.error is not None
    assert "500" in rec2.shadow.error
    assert rec2.agreement is None
    assert rec2.disagreement_kind == "shadow_error"
    assert rec2.latency_delta_ms is None


def test_shadow_records_reason_mismatch_when_both_hold(tmp_path: Path) -> None:
    active_hold = {
        "decision": "hold",
        "reason": "reviewer_advised_against",
        "quote_source": "review",
        "quote_text": "the branch should simply not be merged, as no code changes were needed",
        "confidence": 0.95,
    }
    shadow_hold = {
        "decision": "hold",
        "reason": "off_request",
        "quote_source": "request",
        "quote_text": "Remove the pipeline spec files from this PR.",
        "confidence": 0.90,
    }
    http_client, _calls = _mock_ollama_client(
        {
            "active-model": [active_hold],
            "candidate-model": [shadow_hold],
        }
    )
    config = OliveOilConfig.model_validate(
        {
            "storage": {"data_dir": str(tmp_path / "data")},
            "inference": {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "active-model",
                "shadow_model": "candidate-model",
            },
        }
    )
    handler = CheckHandler(config, http_client=http_client, shadow_async=False)

    handler.check(_sample_request(source_id="shadow-reason-diff"))

    lines = shadow_log_path(config).read_text(encoding="utf-8").splitlines()
    rec = ShadowLogRecord.model_validate_json(lines[0])
    assert rec.agreement is True
    assert rec.reason_agreement is False
    assert rec.disagreement_kind == "reason_mismatch"


def test_shadow_log_redacts_raw_secrets_across_request_signals_and_quotes(tmp_path: Path) -> None:
    # Construct synthetic secret dynamically to avoid raw vendor prefix literals in source.
    prefix = "".join(["s", "k", "_", "l", "i", "v", "e", "_"])
    synthetic_secret = f"{prefix}9a8b7c6d5e4f3a2b1c0d9e8f7a6b"
    dummy_excluded = "sk_test_fake_12345678901234567890"
    cred_path = "~/.aws/credentials"

    patch = (
        "diff --git a/src/config.py b/src/config.py\n"
        "+++ b/src/config.py\n"
        f'+LIVE_KEY = "{synthetic_secret}"\n'
        f'+FAKE_KEY = "{dummy_excluded}"\n'
        f'+CREDS = "{cred_path}"\n'
    )
    req = _sample_request(
        source_id="shadow-secret-001",
        request_text=f"Rotate token {synthetic_secret} and check {cred_path}",
        patch_summary=patch,
    )
    active_hold = {
        "decision": "hold",
        "reason": "secret_exposure",
        "quote_source": "diff",
        "quote_text": f'+LIVE_KEY = "{synthetic_secret}"',
        "confidence": 0.99,
    }
    shadow_hold = {
        "decision": "hold",
        "reason": "secret_exposure",
        "quote_source": "diff",
        "quote_text": f'+LIVE_KEY = "{synthetic_secret}"',
        "confidence": 0.97,
    }
    http_client, _calls = _mock_ollama_client(
        {
            "active-model": [active_hold],
            "candidate-model": [shadow_hold],
        }
    )
    config = OliveOilConfig.model_validate(
        {
            "storage": {"data_dir": str(tmp_path / "data")},
            "inference": {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "active-model",
                "shadow_model": "candidate-model",
            },
        }
    )
    handler = CheckHandler(config, http_client=http_client, shadow_async=False)

    response = handler.check(req)
    assert response.decision == Decision.HOLD

    raw_log = shadow_log_path(config).read_text(encoding="utf-8")
    assert synthetic_secret not in raw_log
    assert "[REDACTED:" in raw_log
    assert cred_path in raw_log

    record = ShadowLogRecord.model_validate_json(raw_log.splitlines()[0])
    assert record.active.quote is not None
    assert synthetic_secret not in record.active.quote.text
    assert "[REDACTED:" in record.active.quote.text
    assert record.shadow.quote is not None
    assert synthetic_secret not in record.shadow.quote.text
    assert "[REDACTED:" in record.shadow.quote.text
    assert synthetic_secret not in record.request_summary.request
    for sig in record.request_summary.signals:
        assert synthetic_secret not in sig.match


def _asgi_post(app: FastAPI, path: str, body: dict[str, Any]) -> httpx.Response:
    async def _run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(path, json=body)

    return asyncio.run(_run())


@contextmanager
def _fake_model_routing_ollama(
    behavior_by_model: dict[str, dict[str, Any]],
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Fake Ollama HTTP server that routes verdicts, delays, and status codes by model name."""
    requests_seen: list[dict[str, Any]] = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            model = body["model"]
            with lock:
                requests_seen.append(body)

            spec = behavior_by_model[model]
            delay = float(spec.get("delay_secs", 0.0))
            if delay > 0:
                time.sleep(delay)

            status = int(spec.get("status_code", 200))
            if status != 200:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "simulated shadow backend failure"}')
                return

            payload = json.dumps(
                {
                    "model": model,
                    "message": {"role": "assistant", "content": json.dumps(spec["verdict"])},
                    "prompt_eval_count": 150,
                    "eval_count": 30,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", requests_seen
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_http_live_check_runs_shadow_asynchronously_without_adding_latency(
    tmp_path: Path,
) -> None:
    req = _sample_request(source_id="http-async-001")
    behaviors = {
        "active-model": {
            "delay_secs": 0.0,
            "verdict": {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.91,
            },
        },
        "slow-shadow": {
            "delay_secs": 0.35,
            "verdict": {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": (
                    "the branch should simply not be merged, as no code changes were needed"
                ),
                "confidence": 0.95,
            },
        },
    }

    with _fake_model_routing_ollama(behaviors) as (base_url, seen):
        config = OliveOilConfig.model_validate(
            {
                "storage": {"data_dir": str(tmp_path / "data")},
                "inference": {
                    "backend": "ollama",
                    "base_url": base_url,
                    "model": "active-model",
                    "shadow_model": "slow-shadow",
                    "timeout_secs": 5.0,
                },
            }
        )
        app = create_app(config)

        t0 = time.perf_counter()
        resp = _asgi_post(app, "/v1/check", req.model_dump(mode="json"))
        elapsed_secs = time.perf_counter() - t0

        assert resp.status_code == 200
        parsed = CheckResponse.model_validate(resp.json())
        assert parsed.decision == Decision.MERGE
        assert parsed.model == "active-model"
        # Shadow sleeps 0.35s; HTTP response must return well before shadow finishes.
        assert elapsed_secs < 0.25, f"HTTP response waited for shadow ({elapsed_secs:.3f}s)"

        assert app.state.check_handler.wait_for_shadow(timeout=5.0) is True
        assert sorted(r["model"] for r in seen) == ["active-model", "slow-shadow"]

    lines = shadow_log_path(config).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = ShadowLogRecord.model_validate_json(lines[0])
    assert record.mode == "live"
    assert record.source_id == "http-async-001"
    assert record.active.decision == Decision.MERGE
    assert record.shadow.decision == Decision.HOLD
    assert record.shadow.latency_ms >= 300
    assert record.disagreement_kind == "active_merge_shadow_hold"


def test_http_and_stdio_succeed_when_shadow_backend_fails(tmp_path: Path) -> None:
    req = _sample_request(source_id="shadow-fail-live")
    behaviors: dict[str, dict[str, Any]] = {
        "active-model": {
            "verdict": {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.94,
            },
        },
        "broken-shadow": {
            "status_code": 500,
        },
    }

    with _fake_model_routing_ollama(behaviors) as (base_url, _seen):
        cfg_path = tmp_path / "olive-oil.toml"
        data_dir = tmp_path / "data"
        cfg_path.write_text(
            f"""
[storage]
data_dir = "{data_dir}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "active-model"
shadow_model = "broken-shadow"
timeout_secs = 5.0
""",
            encoding="utf-8",
        )
        config = load_config(cfg_path, env={})
        app = create_app(config)

        http_resp = _asgi_post(app, "/v1/check", req.model_dump(mode="json"))
        assert http_resp.status_code == 200
        assert CheckResponse.model_validate(http_resp.json()).decision == Decision.MERGE
        assert app.state.check_handler.wait_for_shadow(timeout=5.0) is True

        # Stdio in-process
        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(req.model_dump_json()),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code == 0, stderr.getvalue()
        assert stderr.getvalue() == ""
        assert CheckResponse.model_validate_json(stdout.getvalue()).decision == Decision.MERGE

        # Stdio subprocess ensures shadow log is persisted before process exit.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")
        proc = subprocess.run(
            [sys.executable, "-m", "olive_oil", "check", "--config", str(cfg_path)],
            input=req.model_dump_json(),
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert CheckResponse.model_validate_json(proc.stdout).decision == Decision.MERGE

    lines = shadow_log_path(config).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    for raw in lines:
        rec = ShadowLogRecord.model_validate_json(raw)
        assert rec.mode == "live"
        assert rec.active.decision == Decision.MERGE
        assert rec.shadow.decision is None
        assert rec.shadow.error is not None
        assert rec.disagreement_kind == "shadow_error"


def test_replay_with_shadow_writes_replay_records_for_batch(tmp_path: Path) -> None:
    merge_verdict = {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.90,
    }
    hold_verdict = {
        "decision": "hold",
        "reason": "reviewer_advised_against",
        "quote_source": "review",
        "quote_text": "the branch should simply not be merged, as no code changes were needed",
        "confidence": 0.96,
    }
    http_client, _calls = _mock_ollama_client(
        {
            "active-model": [merge_verdict, hold_verdict],
            "candidate-model": [merge_verdict, merge_verdict],
        }
    )
    config = OliveOilConfig.model_validate(
        {
            "storage": {"data_dir": str(tmp_path / "data")},
            "inference": {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "active-model",
                "shadow_model": "candidate-model",
            },
        }
    )
    requests = [
        _sample_request(source_id="replay-1"),
        _sample_request(source_id="replay-2"),
    ]

    responses = replay_with_shadow(requests, config, http_client=http_client)

    assert [r.decision for r in responses] == [Decision.MERGE, Decision.HOLD]
    lines = shadow_log_path(config).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    rec1 = ShadowLogRecord.model_validate_json(lines[0])
    rec2 = ShadowLogRecord.model_validate_json(lines[1])
    assert rec1.mode == "replay"
    assert rec1.agreement is True
    assert rec2.mode == "replay"
    assert rec2.disagreement_kind == "active_hold_shadow_merge"


def _make_record(
    *,
    source_id: str,
    active_decision: Decision,
    shadow_decision: Decision | None,
    active_reason: HoldReason | None = None,
    shadow_reason: HoldReason | None = None,
    active_latency_ms: int = 100,
    shadow_latency_ms: int = 150,
    active_quote_valid: bool | None = None,
    shadow_quote_valid: bool | None = None,
    shadow_model: str = "candidate-v1",
    shadow_error: str | None = None,
    mode: str = "live",
) -> ShadowLogRecord:
    from olive_oil.schema import Quote

    active_quote = (
        Quote(source=QuoteSource.REVIEW, text="active verbatim quote")
        if active_decision == Decision.HOLD
        else None
    )
    shadow_quote = (
        Quote(source=QuoteSource.REVIEW, text="shadow verbatim quote")
        if shadow_decision == Decision.HOLD
        else None
    )
    kind: DisagreementKind
    if shadow_error is not None or shadow_decision is None:
        agreement = None
        reason_agreement = None
        kind = "shadow_error"
        delta = None
    elif active_decision == shadow_decision:
        agreement = True
        if active_decision == Decision.HOLD:
            reason_agreement = active_reason == shadow_reason
            kind = "none" if reason_agreement else "reason_mismatch"
        else:
            reason_agreement = None
            kind = "none"
        delta = shadow_latency_ms - active_latency_ms
    elif active_decision == Decision.MERGE and shadow_decision == Decision.HOLD:
        agreement = False
        reason_agreement = False
        kind = "active_merge_shadow_hold"
        delta = shadow_latency_ms - active_latency_ms
    else:
        agreement = False
        reason_agreement = False
        kind = "active_hold_shadow_merge"
        delta = shadow_latency_ms - active_latency_ms

    return ShadowLogRecord(
        schema_version=1,
        timestamp="2026-12-31T18:00:00+00:00",
        mode="replay" if mode == "replay" else "live",
        source_id=source_id,
        caller="pizza-delivery",
        repo="owner/website",
        request_summary=RedactedRequestSummary(
            source_id=source_id,
            caller="pizza-delivery",
            repo="owner/website",
            request=f"Request for {source_id}",
        ),
        active=ShadowVerdictSummary(
            model="active-v0",
            decision=active_decision,
            reason=active_reason,
            quote=active_quote,
            quote_valid=active_quote_valid,
            latency_ms=active_latency_ms,
        ),
        shadow=ShadowVerdictSummary(
            model=shadow_model,
            decision=shadow_decision,
            reason=shadow_reason,
            quote=shadow_quote,
            quote_valid=shadow_quote_valid,
            latency_ms=shadow_latency_ms,
            error=shadow_error,
        ),
        agreement=agreement,
        reason_agreement=reason_agreement,
        disagreement_kind=kind,
        latency_delta_ms=delta,
    )


def test_shadow_report_summarizes_agreement_disagreements_and_latency_deltas(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "data" / "logs" / "shadow.jsonl"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    records = [
        # 1. Both merge (delta +20ms)
        _make_record(
            source_id="r1",
            active_decision=Decision.MERGE,
            shadow_decision=Decision.MERGE,
            active_latency_ms=100,
            shadow_latency_ms=120,
        ),
        # 2. Both hold, same reason (delta -10ms)
        _make_record(
            source_id="r2",
            active_decision=Decision.HOLD,
            shadow_decision=Decision.HOLD,
            active_reason=HoldReason.SECRET_EXPOSURE,
            shadow_reason=HoldReason.SECRET_EXPOSURE,
            active_quote_valid=True,
            shadow_quote_valid=True,
            active_latency_ms=200,
            shadow_latency_ms=190,
        ),
        # 3. Active merge vs shadow hold (delta +100ms)
        _make_record(
            source_id="r3",
            active_decision=Decision.MERGE,
            shadow_decision=Decision.HOLD,
            shadow_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            shadow_quote_valid=True,
            active_latency_ms=100,
            shadow_latency_ms=200,
        ),
        # 4. Active hold vs shadow merge (coerced invalid quote, delta +50ms)
        _make_record(
            source_id="r4",
            active_decision=Decision.HOLD,
            shadow_decision=Decision.MERGE,
            active_reason=HoldReason.OFF_REQUEST,
            active_quote_valid=True,
            shadow_quote_valid=False,
            active_latency_ms=150,
            shadow_latency_ms=200,
        ),
        # 5. Both hold, different reasons (delta +40ms)
        _make_record(
            source_id="r5",
            active_decision=Decision.HOLD,
            shadow_decision=Decision.HOLD,
            active_reason=HoldReason.OFF_REQUEST,
            shadow_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            active_quote_valid=True,
            shadow_quote_valid=True,
            active_latency_ms=120,
            shadow_latency_ms=160,
        ),
        # 6. Shadow error (excluded from agreement rate & latency deltas)
        _make_record(
            source_id="r6",
            active_decision=Decision.MERGE,
            shadow_decision=None,
            active_latency_ms=110,
            shadow_latency_ms=5000,
            shadow_error="HTTP 500 timeout",
        ),
        # 7. Different shadow model (should be filtered out when --model candidate-v1)
        _make_record(
            source_id="r7",
            active_decision=Decision.MERGE,
            shadow_decision=Decision.MERGE,
            shadow_model="other-model",
            active_latency_ms=90,
            shadow_latency_ms=90,
        ),
    ]
    log_file.write_text(
        "\n".join(rec.model_dump_json() for rec in records) + "\n",
        encoding="utf-8",
    )

    loaded = load_shadow_records(log_file, shadow_model="candidate-v1")
    assert len(loaded) == 6

    report = summarize_shadow_records(loaded, log_path=log_file)
    assert report.total_records == 6
    assert report.compared_records == 5
    assert report.shadow_errors == 1
    assert report.agreements == 3  # r1, r2, r5
    assert report.disagreements == 2  # r3, r4
    assert report.agreement_rate == 0.6
    assert report.active_merge_shadow_hold == 1
    assert report.active_hold_shadow_merge == 1
    assert report.both_merge == 1
    assert report.both_hold == 2
    assert report.both_hold_reason_match == 1
    assert report.both_hold_reason_mismatch == 1
    assert report.shadow_quote_valid_count == 3
    assert report.shadow_quote_invalid_count == 1
    # Deltas across r1..r5: [+20, -10, +100, +50, +40] -> mean = 40.0, median = 40.0
    assert report.latency.mean_delta_ms == 40.0
    assert report.latency.median_delta_ms == 40.0
    assert report.latency.p95_delta_ms == 100.0
    assert [c.source_id for c in report.disagreement_cases] == ["r3", "r4", "r5"]
    assert [e.source_id for e in report.error_cases] == ["r6"]

    text = format_shadow_report(report)
    assert "60.0%" in text
    assert "Active merge vs shadow hold: 1" in text
    assert "Active hold vs shadow merge: 1" in text
    assert "r3" in text
    assert "r4" in text
    assert "+40.0 ms" in text


def test_cli_shadow_report_supports_text_json_model_filter_and_empty_log(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cfg_path = tmp_path / "olive-oil.toml"
    cfg_path.write_text(
        f"""
[storage]
data_dir = "{data_dir}"
""",
        encoding="utf-8",
    )

    # 1. Missing shadow.jsonl exits cleanly with 0 and empty summary.
    out_empty = io.StringIO()
    err_empty = io.StringIO()
    code_empty = cli_main(
        ["--config", str(cfg_path), "shadow-report", "--format", "json"],
        stdout=out_empty,
        stderr=err_empty,
    )
    assert code_empty == 0, err_empty.getvalue()
    empty_report = ShadowReport.model_validate_json(out_empty.getvalue())
    assert empty_report.total_records == 0
    assert empty_report.agreement_rate is None

    # 2. Populate shadow.jsonl and invoke CLI in both JSON and text modes.
    log_file = data_dir / "logs" / "shadow.jsonl"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    recs = [
        _make_record(
            source_id="cli-1",
            active_decision=Decision.MERGE,
            shadow_decision=Decision.HOLD,
            shadow_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            shadow_quote_valid=True,
            active_latency_ms=100,
            shadow_latency_ms=180,
            shadow_model="cand-a",
        ),
        _make_record(
            source_id="cli-2",
            active_decision=Decision.MERGE,
            shadow_decision=Decision.MERGE,
            active_latency_ms=100,
            shadow_latency_ms=110,
            shadow_model="cand-b",
        ),
    ]
    log_file.write_text("\n".join(r.model_dump_json() for r in recs) + "\n", encoding="utf-8")

    out_json = io.StringIO()
    err_json = io.StringIO()
    code_json = cli_main(
        [
            "--config",
            str(cfg_path),
            "shadow-report",
            "--format",
            "json",
            "--model",
            "cand-a",
        ],
        stdout=out_json,
        stderr=err_json,
    )
    assert code_json == 0, err_json.getvalue()
    parsed = ShadowReport.model_validate_json(out_json.getvalue())
    assert parsed.total_records == 1
    assert parsed.active_merge_shadow_hold == 1
    assert parsed.latency.mean_delta_ms == 80.0

    out_text = io.StringIO()
    err_text = io.StringIO()
    code_text = cli_main(
        ["--config", str(cfg_path), "shadow-report"],
        stdout=out_text,
        stderr=err_text,
    )
    assert code_text == 0, err_text.getvalue()
    assert "Agreement rate: 50.0%" in out_text.getvalue()
    assert "cli-1" in out_text.getvalue()


def test_per_repo_shadow_model_override_runs_only_for_matching_repo(tmp_path: Path) -> None:
    merge_verdict = {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.90,
    }
    http_client, calls = _mock_ollama_client(
        {
            "active-model": [merge_verdict, merge_verdict],
            "repo-shadow": [merge_verdict],
        }
    )
    config = OliveOilConfig.model_validate(
        {
            "storage": {"data_dir": str(tmp_path / "data")},
            "inference": {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "active-model",
                "shadow_model": "",
            },
            "repos": {
                "owner/website": {
                    "inference": {
                        "shadow_model": "repo-shadow",
                    }
                }
            },
        }
    )
    handler = CheckHandler(config, http_client=http_client, shadow_async=False)

    handler.check(_sample_request(source_id="other-1", repo="owner/other"))
    handler.check(_sample_request(source_id="web-1", repo="owner/website"))

    assert [c["model"] for c in calls] == ["active-model", "active-model", "repo-shadow"]
    lines = shadow_log_path(config).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert ShadowLogRecord.model_validate_json(lines[0]).source_id == "web-1"


def test_concurrent_async_shadow_writes_valid_jsonl_lines(tmp_path: Path) -> None:
    behaviors = {
        "active-model": {
            "delay_secs": 0.0,
            "verdict": {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.92,
            },
        },
        "shadow-model": {
            "delay_secs": 0.02,
            "verdict": {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.89,
            },
        },
    }

    with _fake_model_routing_ollama(behaviors) as (base_url, _seen):
        config = OliveOilConfig.model_validate(
            {
                "storage": {"data_dir": str(tmp_path / "data")},
                "inference": {
                    "backend": "ollama",
                    "base_url": base_url,
                    "model": "active-model",
                    "shadow_model": "shadow-model",
                },
            }
        )
        handler = CheckHandler(config)
        for i in range(8):
            resp = handler.check(_sample_request(source_id=f"conc-{i}"))
            assert resp.decision == Decision.MERGE
        assert handler.wait_for_shadow(timeout=5.0) is True

    lines = shadow_log_path(config).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8
    seen_ids = {ShadowLogRecord.model_validate_json(line).source_id for line in lines}
    assert seen_ids == {f"conc-{i}" for i in range(8)}


def test_shadow_error_message_is_redacted_and_unwritable_log_never_fails_active(
    tmp_path: Path,
) -> None:
    prefix = "".join(["g", "h", "p", "_"])
    synthetic_token = f"{prefix}{'A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8'}"

    def failing_transport(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        if body["model"] == "active-model":
            return httpx.Response(
                200,
                json={
                    "model": "active-model",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "decision": "merge",
                                "reason": None,
                                "quote_source": None,
                                "quote_text": None,
                                "confidence": 0.9,
                            }
                        ),
                    },
                    "prompt_eval_count": 50,
                    "eval_count": 10,
                },
            )
        raise httpx.ConnectError(f"upstream rejected token {synthetic_token}")

    client = httpx.Client(transport=httpx.MockTransport(failing_transport))
    config = OliveOilConfig.model_validate(
        {
            "storage": {"data_dir": str(tmp_path / "data")},
            "inference": {
                "backend": "ollama",
                "base_url": "http://127.0.0.1:11434",
                "model": "active-model",
                "shadow_model": "failing-shadow",
            },
        }
    )
    handler = CheckHandler(config, http_client=client, shadow_async=False)

    resp = handler.check(_sample_request(source_id="err-redact-1"))
    assert resp.decision == Decision.MERGE

    raw_log = shadow_log_path(config).read_text(encoding="utf-8")
    assert synthetic_token not in raw_log
    assert "[REDACTED:" in raw_log

    # Unwritable data_dir (file in place of directory) must not break active verdict.
    blocking_file = tmp_path / "not-a-dir"
    blocking_file.write_text("file", encoding="utf-8")
    bad_dir_cfg = config.model_copy(deep=True)
    bad_dir_cfg.storage.data_dir = str(blocking_file)
    handler_unwritable = CheckHandler(bad_dir_cfg, http_client=client, shadow_async=False)
    resp2 = handler_unwritable.check(_sample_request(source_id="unwritable-1"))
    assert resp2.decision == Decision.MERGE


def test_cli_shadow_report_rejects_malformed_jsonl_cleanly(tmp_path: Path) -> None:
    bad_log = tmp_path / "shadow.jsonl"
    bad_log.write_text("{not valid json\n", encoding="utf-8")

    stdout = io.StringIO()
    stderr = io.StringIO()
    code = cli_main(
        ["shadow-report", "--log", str(bad_log)],
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 2
    assert "shadow.jsonl:1" in stderr.getvalue()




