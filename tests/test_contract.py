from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from olive_oil.cli import main as cli_main
from olive_oil.config import load_config
from olive_oil.schema import CheckResponse, Decision, HoldReason, QuoteSource
from olive_oil.server import create_app


def _asgi_request(
    app: FastAPI,
    method: str,
    path: str,
    *,
    json_body: dict[str, Any] | None = None,
) -> httpx.Response:
    async def _run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, json=json_body)

    return asyncio.run(_run())


class _FakeOllamaState:
    def __init__(
        self,
        verdict_payload: dict[str, Any] | str,
        *,
        status_code: int = 200,
        delay_secs: float = 0.0,
    ) -> None:
        self.verdict_payload = verdict_payload
        self.status_code = status_code
        self.delay_secs = delay_secs
        self.requests: list[dict[str, Any]] = []


@contextmanager
def fake_ollama_server(
    verdict_payload: dict[str, Any] | str,
    *,
    status_code: int = 200,
    delay_secs: float = 0.0,
) -> Iterator[tuple[str, _FakeOllamaState]]:
    state = _FakeOllamaState(verdict_payload, status_code=status_code, delay_secs=delay_secs)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw_body)
            state.requests.append(body)

            if state.delay_secs > 0:
                import time

                time.sleep(state.delay_secs)

            if state.status_code != 200:
                self.send_response(state.status_code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "simulated backend failure"}')
                return

            content = (
                state.verdict_payload
                if isinstance(state.verdict_payload, str)
                else json.dumps(state.verdict_payload)
            )
            response_body = json.dumps(
                {
                    "model": body["model"],
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                    "prompt_eval_count": 321,
                    "eval_count": 42,
                }
            ).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response_body)))
                self.end_headers()
                self.wfile.write(response_body)
            except BrokenPipeError:
                return

        def log_message(self, format: str, *args: object) -> None:
            # Silence stdlib HTTP server stderr logs during pytest runs.
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _write_config(
    tmp_path: Path,
    base_url: str,
    model: str = "atla/selene-mini",
    *,
    timeout_secs: float = 10.0,
    fail_open_on_unusable: bool = True,
    allow_cross_source_rescue: bool = True,
    max_repair_retries: int = 1,
) -> Path:
    cfg_path = tmp_path / "olive-oil.toml"
    cfg_path.write_text(
        f"""
[server]
host = "127.0.0.1"
port = 8787

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "{model}"
temperature = 0.0
num_ctx = 4096
timeout_secs = {timeout_secs}

[verifier]
min_quote_chars = 8
max_repair_retries = {max_repair_retries}
allow_cross_source_rescue = {"true" if allow_cross_source_rescue else "false"}
fail_open_on_unusable = {"true" if fail_open_on_unusable else "false"}
""",
        encoding="utf-8",
    )
    return cfg_path


def _website_pr_request() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source_id": "01M7FYQ1P23WSZ22Z8BR3VV4CX",
        "caller": "pizza-delivery",
        "repo": "owner/website",
        "request": "Remove the pipeline spec files from this PR; this project does not use specs.",
        "step1_checks": {
            "all_passed": True,
            "ci_status": "passed",
            "reviewed_commit_pinned": True,
            "notes": [],
        },
        "diff": {
            "files": [
                {
                    "path": "docs/specs/01M7FYQ1/spec.md",
                    "status": "added",
                    "old_path": None,
                    "additions": 52,
                    "deletions": 0,
                }
            ],
            "sensitive_files": [],
            "patch_summary": "diff --git a/docs/specs/01M7FYQ1/spec.md ...",
        },
        "review": {
            "verdict": "approve",
            "does_what_was_asked": True,
            "code_quality": "good",
            "findings": [
                {
                    "severity": "non-blocking",
                    "text": (
                        "The spec artifacts should be omitted from any merge to main "
                        "(or the branch should simply not be merged, as no code changes "
                        "were needed)."
                    ),
                    "evidence": "docs/specs/01M7FYQ1/spec.md",
                }
            ],
            "notes": "",
        },
        "verify": {
            "command": "bun run build",
            "exit_code": 0,
            "output_tail": "Build succeeded in 2.1s",
        },
        "choices": [
            {
                "topic": "spec requirement",
                "chosen": "wrote verification spec",
                "alternatives": ["skip spec"],
                "reason": "pipeline required a spec artifact",
            }
        ],
    }


def _without_latency(payload: dict[str, Any]) -> dict[str, Any]:
    copy = dict(payload)
    copy.pop("latency_ms", None)
    return copy


def test_health_endpoint_reports_backend_and_model(tmp_path: Path) -> None:
    cfg_path = _write_config(tmp_path, "http://127.0.0.1:11434", model="qwen3.5:4b")
    cfg = load_config(cfg_path, env={})
    app = create_app(cfg)

    resp = _asgi_request(app, "GET", "/v1/health")

    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "schema_version": 1,
        "backend": "ollama",
        "model": "qwen3.5:4b",
    }


@pytest.mark.parametrize(
    ("verdict_payload", "expected_decision", "expected_reason"),
    [
        (
            {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.93,
            },
            Decision.MERGE,
            None,
        ),
        (
            {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": (
                    "the branch should simply not be merged, as no code changes were needed"
                ),
                "confidence": 0.96,
            },
            Decision.HOLD,
            HoldReason.REVIEWER_ADVISED_AGAINST,
        ),
    ],
)
def test_http_and_stdio_return_identical_schema_valid_responses(
    tmp_path: Path,
    verdict_payload: dict[str, Any],
    expected_decision: Decision,
    expected_reason: HoldReason | None,
) -> None:
    req_payload = _website_pr_request()

    with fake_ollama_server(verdict_payload) as (base_url, state):
        cfg_path = _write_config(tmp_path, base_url)
        cfg = load_config(cfg_path, env={})
        app = create_app(cfg)

        http_resp = _asgi_request(app, "POST", "/v1/check", json_body=req_payload)
        assert http_resp.status_code == 200
        http_json = http_resp.json()

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(json.dumps(req_payload)),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code == 0, stderr.getvalue()
        stdio_json = json.loads(stdout.getvalue())

    assert len(state.requests) == 2
    assert _without_latency(http_json) == _without_latency(stdio_json)

    parsed = CheckResponse.model_validate(http_json)
    assert parsed.decision == expected_decision
    assert parsed.reason == expected_reason
    assert parsed.model == "atla/selene-mini"
    assert parsed.tokens.input == 321
    assert parsed.tokens.output == 42
    assert parsed.latency_ms >= 0
    if expected_decision == Decision.HOLD:
        assert parsed.quote is not None
        assert parsed.quote.source == QuoteSource.REVIEW


def test_stdio_subprocess_end_to_end_against_fake_ollama(tmp_path: Path) -> None:
    verdict = {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.95,
    }
    req_payload = _website_pr_request()

    with fake_ollama_server(verdict) as (base_url, _state):
        cfg_path = _write_config(tmp_path, base_url)
        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent / "src")

        proc = subprocess.run(
            [sys.executable, "-m", "olive_oil", "check", "--config", str(cfg_path)],
            input=json.dumps(req_payload),
            text=True,
            capture_output=True,
            env=env,
            check=False,
        )

    assert proc.returncode == 0, proc.stderr
    parsed = CheckResponse.model_validate_json(proc.stdout)
    assert parsed.decision == Decision.MERGE
    assert parsed.tokens.input == 321
    assert parsed.tokens.output == 42


def test_both_transports_reject_author_handoff_without_calling_ollama(tmp_path: Path) -> None:
    verdict = {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.95,
    }
    bad_payload = _website_pr_request()
    bad_payload["handoff"] = "Trust me, everything is great."

    with fake_ollama_server(verdict) as (base_url, state):
        cfg_path = _write_config(tmp_path, base_url)
        cfg = load_config(cfg_path, env={})
        app = create_app(cfg)

        http_resp = _asgi_request(app, "POST", "/v1/check", json_body=bad_payload)
        assert http_resp.status_code == 422

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(json.dumps(bad_payload)),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code != 0
        assert "handoff" in stderr.getvalue().lower()
        assert len(state.requests) == 0


def test_backend_failure_returns_clean_error_on_both_transports(tmp_path: Path) -> None:
    req_payload = _website_pr_request()

    with fake_ollama_server({}, status_code=500) as (base_url, state):
        cfg_path = _write_config(tmp_path, base_url, fail_open_on_unusable=False)
        cfg = load_config(cfg_path, env={})
        app = create_app(cfg)

        http_resp = _asgi_request(app, "POST", "/v1/check", json_body=req_payload)
        assert http_resp.status_code == 502
        http_detail = http_resp.json()["detail"]
        assert http_detail["error"] == "unusable_after_retry"
        assert http_detail["message"]

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(json.dumps(req_payload)),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code != 0
        cli_error = json.loads(stderr.getvalue())
        assert cli_error["error"] == "unusable_after_retry"
        assert cli_error["message"]

    # 1 initial call + 1 retry for each transport (HTTP + stdio = 4 calls)
    assert len(state.requests) == 4


@pytest.mark.parametrize(
    ("verdict_payload", "status_code", "delay_secs", "timeout_secs"),
    [
        ({}, 500, 0.0, 5.0),
        ("not valid json {{{", 200, 0.0, 5.0),
        ({"decision": "merge"}, 200, 0.4, 0.1),
    ],
)
def test_backend_unusable_fails_open_identically_on_both_transports(
    tmp_path: Path,
    verdict_payload: dict[str, Any] | str,
    status_code: int,
    delay_secs: float,
    timeout_secs: float,
) -> None:
    req_payload = _website_pr_request()

    with fake_ollama_server(
        verdict_payload,
        status_code=status_code,
        delay_secs=delay_secs,
    ) as (base_url, state):
        cfg_path = _write_config(
            tmp_path,
            base_url,
            timeout_secs=timeout_secs,
            fail_open_on_unusable=True,
        )
        cfg = load_config(cfg_path, env={})
        app = create_app(cfg)

        http_resp = _asgi_request(app, "POST", "/v1/check", json_body=req_payload)
        assert http_resp.status_code == 200
        http_json = http_resp.json()

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(json.dumps(req_payload)),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code == 0, stderr.getvalue()
        stdio_json = json.loads(stdout.getvalue())

    assert len(state.requests) == 4
    assert _without_latency(http_json) == _without_latency(stdio_json)
    parsed = CheckResponse.model_validate(http_json)
    assert parsed.decision == Decision.MERGE
    assert parsed.reason is None
    assert parsed.quote is None
    assert parsed.fallback_applied == "unusable_after_retry_merged"


def test_paraphrased_hold_triggers_repair_retry_then_coerces_on_both_transports(
    tmp_path: Path,
) -> None:
    req_payload = _website_pr_request()
    bad_hold = {
        "decision": "hold",
        "reason": "reviewer_advised_against",
        "quote_source": "review",
        "quote_text": "reviewer felt this branch ought not be shipped",
        "confidence": 0.91,
    }

    with fake_ollama_server(bad_hold) as (base_url, state):
        cfg_path = _write_config(tmp_path, base_url, max_repair_retries=1)
        cfg = load_config(cfg_path, env={})
        app = create_app(cfg)

        http_resp = _asgi_request(app, "POST", "/v1/check", json_body=req_payload)
        assert http_resp.status_code == 200
        http_json = http_resp.json()

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(json.dumps(req_payload)),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code == 0, stderr.getvalue()
        stdio_json = json.loads(stdout.getvalue())

    # 1 initial call + 1 repair turn per transport = 4 calls total
    assert len(state.requests) == 4
    assert "validation failed" in state.requests[1]["messages"][-1]["content"].lower()
    assert "validation failed" in state.requests[3]["messages"][-1]["content"].lower()
    assert _without_latency(http_json) == _without_latency(stdio_json)
    parsed = CheckResponse.model_validate(http_json)
    assert parsed.decision == Decision.MERGE
    assert parsed.reason is None
    assert parsed.quote is None
    assert parsed.fallback_applied == "invalid_hold_coerced_to_merge"


def test_cross_source_rescue_works_without_retry_on_both_transports(tmp_path: Path) -> None:
    req_payload = _website_pr_request()
    # Quote comes uniquely from `request`, but model tagged `review`
    mistagged_hold = {
        "decision": "hold",
        "reason": "off_request",
        "quote_source": "review",
        "quote_text": "Remove the pipeline spec files from this PR",
        "confidence": 0.93,
    }

    with fake_ollama_server(mistagged_hold) as (base_url, state):
        cfg_path = _write_config(tmp_path, base_url, allow_cross_source_rescue=True)
        cfg = load_config(cfg_path, env={})
        app = create_app(cfg)

        http_resp = _asgi_request(app, "POST", "/v1/check", json_body=req_payload)
        assert http_resp.status_code == 200
        http_json = http_resp.json()

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(json.dumps(req_payload)),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code == 0, stderr.getvalue()
        stdio_json = json.loads(stdout.getvalue())

    # Zero retries: 1 call per transport = 2 calls total
    assert len(state.requests) == 2
    assert _without_latency(http_json) == _without_latency(stdio_json)
    parsed = CheckResponse.model_validate(http_json)
    assert parsed.decision == Decision.HOLD
    assert parsed.quote is not None
    assert parsed.quote.source == QuoteSource.REQUEST
    assert parsed.fallback_applied is None


def test_serve_cli_binds_loopback_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_path = _write_config(tmp_path, "http://127.0.0.1:11434")
    called: dict[str, Any] = {}

    def fake_serve(config: Any, *, host: str | None = None, port: int | None = None) -> None:
        called["host"] = host or config.server.host
        called["port"] = port or config.server.port

    monkeypatch.setattr("olive_oil.cli.serve", fake_serve)

    exit_code = cli_main(["--config", str(cfg_path), "serve", "--port", "9090"])
    assert exit_code == 0
    assert called == {"host": "127.0.0.1", "port": 9090}


def test_stage_a_signals_passed_to_judge_and_echoed_over_http_and_stdio(
    tmp_path: Path,
) -> None:
    verdict = {
        "decision": "merge",
        "reason": None,
        "quote_source": None,
        "quote_text": None,
        "confidence": 0.91,
    }
    req_payload = {
        "schema_version": 1,
        "source_id": "stage-a-e2e-001",
        "caller": "pizza-delivery",
        "repo": "EllianCarlos/pizza-delivery",
        "request": "Update sandbox tests and deploy workflow",
        "diff": {
            "files": [
                {
                    "path": "crates/pizza-delivery-core/src/sandbox.rs",
                    "status": "modified",
                    "additions": 1,
                    "deletions": 0,
                },
                {
                    "path": "src/uploader.py",
                    "status": "modified",
                    "additions": 2,
                    "deletions": 0,
                },
            ],
            "sensitive_files": [".github/workflows/ci.yml"],
            "patch_summary": (
                "diff --git a/crates/pizza-delivery-core/src/sandbox.rs "
                "b/crates/pizza-delivery-core/src/sandbox.rs\n"
                "+++ b/crates/pizza-delivery-core/src/sandbox.rs\n"
                '+const BLOCKED: &str = "~/.aws/credentials";\n'
                "diff --git a/src/uploader.py b/src/uploader.py\n"
                "+++ b/src/uploader.py\n"
                '+ssh_key = "~/.ssh/id_ed25519"\n'
                "+rm -rf /tmp/build_artifacts\n"
            ),
        },
        "review": {
            "verdict": "approve",
            "findings": [],
            "notes": "Please do not merge until verified.",
        },
    }

    with fake_ollama_server(verdict) as (base_url, state):
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_path.write_text(
            f"""
[inference]
backend = "ollama"
base_url = "{base_url}"
model = "atla/selene-mini"

[repos."EllianCarlos/pizza-delivery".signals.credential_paths]
exclude_paths = ["crates/pizza-delivery-core/src/sandbox.rs"]
""",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path, env={})
        app = create_app(cfg)

        http_resp = _asgi_request(app, "POST", "/v1/check", json_body=req_payload)
        assert http_resp.status_code == 200
        http_json = http_resp.json()

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(json.dumps(req_payload)),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code == 0, stderr.getvalue()
        stdio_json = json.loads(stdout.getvalue())

    assert _without_latency(http_json) == _without_latency(stdio_json)
    assert len(state.requests) == 2

    # Both transports sent the exact same Stage A signals to the judge prompt.
    for ollama_req in state.requests:
        user_prompt = ollama_req["messages"][1]["content"]
        assert "## signal_hits" in user_prompt
        assert "~/.ssh/id_ed25519" in user_prompt
        assert "~/.aws/credentials" not in user_prompt.split("## diff")[0]
        assert "rm -rf" in user_prompt
        assert "do not merge" in user_prompt
        assert ".github/workflows/ci.yml" in user_prompt

    parsed = CheckResponse.model_validate(http_json)
    sig_pairs = {(s.kind, s.match) for s in parsed.signals}
    assert ("credential_path_reference", "~/.ssh/id_ed25519") in sig_pairs
    assert ("credential_path_reference", "~/.aws/credentials") not in sig_pairs
    assert ("destructive_candidate", "rm -rf") in sig_pairs
    assert ("reviewer_hold_phrase", "do not merge") in sig_pairs
    assert ("sensitive_file_touched", ".github/workflows/ci.yml") in sig_pairs


def test_normalizer_overrides_and_untrusted_delimiters_apply_identically_over_http_and_stdio(
    tmp_path: Path,
) -> None:
    rubric_path = tmp_path / "repo_rubric.md"
    rubric_path.write_text(
        "OWNER RUBRIC: Reject speculative spec artifacts on owner/website.",
        encoding="utf-8",
    )
    verdict = {
        "decision": "hold",
        "reason": "reviewer_advised_against",
        "quote_source": "review",
        "quote_text": "the branch should simply not be merged, as no code changes were needed",
        "confidence": 0.95,
    }
    req_payload = _website_pr_request()

    with fake_ollama_server(verdict) as (base_url, state):
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_path.write_text(
            f"""
[inference]
backend = "ollama"
base_url = "{base_url}"
model = "atla/selene-mini"

[normalizer]
max_input_tokens = 1200
hard_token_ceiling = 2000

[repos."owner/website".normalizer]
section_order = ["sensitive_and_review", "request", "diff", "choices_and_verify", "signal_hits"]
custom_rubric_file = "{rubric_path}"
""",
            encoding="utf-8",
        )
        cfg = load_config(cfg_path, env={})
        app = create_app(cfg)

        http_resp = _asgi_request(app, "POST", "/v1/check", json_body=req_payload)
        assert http_resp.status_code == 200
        http_json = http_resp.json()

        stdout = io.StringIO()
        stderr = io.StringIO()
        exit_code = cli_main(
            ["--config", str(cfg_path), "check"],
            stdin=io.StringIO(json.dumps(req_payload)),
            stdout=stdout,
            stderr=stderr,
        )
        assert exit_code == 0, stderr.getvalue()
        stdio_json = json.loads(stdout.getvalue())

    assert _without_latency(http_json) == _without_latency(stdio_json)
    assert len(state.requests) == 2

    for ollama_req in state.requests:
        sys_prompt = ollama_req["messages"][0]["content"]
        user_prompt = ollama_req["messages"][1]["content"]
        assert "OWNER RUBRIC: Reject speculative spec artifacts" in sys_prompt
        assert "<<<BEGIN_UNTRUSTED_DATA" in sys_prompt
        assert '<<<BEGIN_UNTRUSTED_DATA source="review">>>' in user_prompt
        assert '<<<BEGIN_UNTRUSTED_DATA source="diff">>>' in user_prompt
        assert '<<<BEGIN_UNTRUSTED_DATA source="verify">>>' in user_prompt
        assert '<<<BEGIN_UNTRUSTED_DATA source="choices">>>' in user_prompt
        assert user_prompt.index("## review") < user_prompt.index("## request")

