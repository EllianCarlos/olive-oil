from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from olive_oil.config import InferenceConfig, OliveOilConfig
from olive_oil.judge import (
    SYSTEM_PROMPT,
    CheckHandler,
    JudgeClient,
    build_judge_messages,
)
from olive_oil.schema import (
    CheckRequest,
    Decision,
    HoldReason,
    QuoteSource,
    Signal,
    judge_output_json_schema,
)


def _sample_request(repo: str = "owner/website") -> CheckRequest:
    return CheckRequest.model_validate(
        {
            "schema_version": 1,
            "source_id": "job-001",
            "caller": "pizza-delivery",
            "repo": repo,
            "request": "Remove the pipeline spec files from this PR.",
            "step1_checks": {
                "all_passed": True,
                "ci_status": "passed",
                "reviewed_commit_pinned": True,
                "notes": [],
            },
            "diff": {
                "files": [
                    {
                        "path": "docs/specs/spec.md",
                        "status": "added",
                        "additions": 10,
                        "deletions": 0,
                    }
                ],
                "sensitive_files": [],
                "patch_summary": "+# Spec file",
            },
            "review": {
                "verdict": "approve",
                "findings": [
                    {
                        "severity": "non-blocking",
                        "text": "The branch should simply not be merged.",
                        "evidence": "docs/specs/spec.md",
                    }
                ],
            },
            "verify": {
                "command": "pytest",
                "exit_code": 0,
                "output_tail": "10 passed",
            },
            "choices": [],
        }
    )


def test_ollama_client_sends_constrained_non_streaming_zero_temp_request() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "model": "atla/selene-mini",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "decision": "hold",
                            "reason": "reviewer_advised_against",
                            "quote_source": "review",
                            "quote_text": "The branch should simply not be merged.",
                            "confidence": 0.94,
                        }
                    ),
                },
                "prompt_eval_count": 412,
                "eval_count": 37,
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = JudgeClient(
            InferenceConfig(
                backend="ollama",
                base_url="http://127.0.0.1:11434",
                model="atla/selene-mini",
                temperature=0.0,
                num_ctx=4096,
            ),
            http_client=http_client,
        )
        messages = build_judge_messages(_sample_request())
        result = client.judge(messages)

    assert len(captured) == 1
    sent = captured[0]
    assert sent["model"] == "atla/selene-mini"
    assert sent["stream"] is False
    assert sent["options"]["temperature"] == 0.0
    assert sent["options"]["num_ctx"] == 4096
    assert sent["format"] == judge_output_json_schema()
    assert sent["messages"][0]["role"] == "system"
    assert sent["messages"][0]["content"] == SYSTEM_PROMPT
    assert "merge" in SYSTEM_PROMPT.lower()
    assert "step 1" in SYSTEM_PROMPT.lower()

    assert result.verdict.decision == Decision.HOLD
    assert result.verdict.reason == HoldReason.REVIEWER_ADVISED_AGAINST
    assert result.verdict.quote_source == QuoteSource.REVIEW
    assert result.verdict.quote_text == "The branch should simply not be merged."
    assert result.verdict.confidence == pytest.approx(0.94)
    assert result.model == "atla/selene-mini"
    assert result.tokens.input == 412
    assert result.tokens.output == 37
    assert result.latency_ms >= 0


@pytest.mark.parametrize("base_url", ["http://127.0.0.1:8000", "http://127.0.0.1:8000/v1"])
def test_openai_compatible_client_sends_json_schema_and_parses_usage(base_url: str) -> None:
    captured_headers: dict[str, str] = {}
    captured_body: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/v1/chat/completions"
        captured_headers.update(dict(request.headers))
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "qwen3.5:4b",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "decision": "merge",
                                    "reason": None,
                                    "quote_source": None,
                                    "quote_text": None,
                                    "confidence": 0.91,
                                }
                            ),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 250, "completion_tokens": 19},
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = JudgeClient(
            InferenceConfig(
                backend="openai-compatible",
                base_url=base_url,
                model="qwen3.5:4b",
                temperature=0.0,
                api_key="test-token",
            ),
            http_client=http_client,
        )
        result = client.judge(build_judge_messages(_sample_request()))

    assert captured_headers.get("authorization") == "Bearer test-token"
    assert captured_body["stream"] is False
    assert captured_body["temperature"] == 0.0
    assert captured_body["response_format"]["type"] == "json_schema"
    assert captured_body["response_format"]["json_schema"]["strict"] is True
    assert captured_body["response_format"]["json_schema"]["schema"] == judge_output_json_schema()

    assert result.verdict.decision == Decision.MERGE
    assert result.verdict.reason is None
    assert result.model == "qwen3.5:4b"
    assert result.tokens.input == 250
    assert result.tokens.output == 19


def test_check_handler_applies_repo_override_and_extension_seams() -> None:
    seen_models: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "decision": "merge",
                            "reason": None,
                            "quote_source": None,
                            "quote_text": None,
                            "confidence": 0.99,
                        }
                    ),
                },
                "prompt_eval_count": 100,
                "eval_count": 15,
            },
        )

    config = OliveOilConfig(
        inference=InferenceConfig(model="default-judge"),
        repos={"owner/special": {"inference": {"model": "repo-specific-judge"}}},
    )
    stub_signal = Signal(kind="reviewer_hold_phrase", source="review", match="not be merged")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        check_handler = CheckHandler(
            config,
            signal_detector=lambda _req, _cfg: [stub_signal],
            http_client=http_client,
        )
        response = check_handler.check(_sample_request(repo="owner/special"))

    assert seen_models == ["repo-specific-judge"]
    assert response.model == "repo-specific-judge"
    assert response.decision == Decision.MERGE
    assert response.signals == [stub_signal]
    assert response.cost_microusd == 0
    assert response.fallback_applied is None


def test_check_handler_runs_stage_a_by_default_and_passes_advisory_signals_to_judge() -> None:
    captured_messages: list[list[dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_messages.append(body["messages"])
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "decision": "hold",
                            "reason": "reviewer_advised_against",
                            "quote_source": "review",
                            "quote_text": "The branch should simply not be merged.",
                            "confidence": 0.96,
                        }
                    ),
                },
                "prompt_eval_count": 210,
                "eval_count": 32,
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        check_handler = CheckHandler(OliveOilConfig(), http_client=http_client)
        response = check_handler.check(_sample_request())

    assert len(captured_messages) == 1
    system_msg = captured_messages[0][0]["content"]
    user_msg = captured_messages[0][1]["content"]

    assert "advisory" in system_msg.lower() or "candidate risks" in system_msg.lower()
    assert "## signal_hits" in user_msg
    assert "reviewer_hold_phrase" in user_msg
    assert "should simply not be merged" in user_msg

    assert any(
        s.kind == "reviewer_hold_phrase"
        and s.source == "review"
        and s.match == "should simply not be merged"
        for s in response.signals
    )
