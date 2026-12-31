from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from olive_oil.config import InferenceConfig, OliveOilConfig, VerifierConfig
from olive_oil.judge import CheckHandler, JudgeClient, JudgeError, build_judge_messages
from olive_oil.schema import (
    CheckRequest,
    Decision,
    HoldReason,
    QuoteSource,
    RawJudgeVerdict,
    Signal,
)
from olive_oil.verify import (
    FALLBACK_INVALID_HOLD,
    FALLBACK_UNUSABLE_MERGED,
    build_allowed_sections,
    normalize_for_match,
    verify_verdict,
    verify_with_retry,
)


def _sample_request() -> CheckRequest:
    return CheckRequest.model_validate(
        {
            "schema_version": 1,
            "source_id": "01M7FYQ1P23WSZ22Z8BR3VV4CX",
            "caller": "pizza-delivery",
            "repo": "owner/website",
            "request": (
                "Remove the pipeline spec files from this PR; this project does not use specs."
            ),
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
                "sensitive_files": [".github/workflows/ci.yml"],
                "patch_summary": "+# Spec file\n+cat ~/.aws/credentials",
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
                "notes": "Please double-check the branch intent.",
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
    )


def test_normalize_for_match_handles_nfc_line_endings_outer_quotes_and_horizontal_ws() -> None:
    # Decomposed Unicode 'e' + combining acute accent -> NFC 'é'
    assert normalize_for_match("cafe\u0301") == "caf\u00e9"

    # Windows and legacy CR line endings -> LF, preserving newlines
    assert normalize_for_match("line 1\r\nline 2\rline 3") == "line 1\nline 2\nline 3"

    # Matching outer quotes and backticks stripped, inner quotes preserved
    assert normalize_for_match('"the branch should not be merged"') == (
        "the branch should not be merged"
    )
    assert normalize_for_match("'the branch should not be merged'") == (
        "the branch should not be merged"
    )
    assert normalize_for_match("`cat ~/.aws/credentials`") == "cat ~/.aws/credentials"
    assert normalize_for_match("```cat ~/.aws/credentials```") == "cat ~/.aws/credentials"
    assert normalize_for_match('"`wrapped twice`"') == "wrapped twice"
    assert normalize_for_match("don't merge this branch") == "don't merge this branch"

    # Horizontal whitespace collapsed to single spaces without collapsing newlines
    assert normalize_for_match("  foo   \t\u00a0 bar\n  baz\t\tqux  ") == "foo bar\n baz qux"


def test_build_allowed_sections_covers_all_five_sources_and_handles_missing_optionals() -> None:
    req = _sample_request()
    sections = build_allowed_sections(req)

    assert set(sections.keys()) == set(QuoteSource)
    assert "Remove the pipeline spec files" in sections[QuoteSource.REQUEST]
    assert "cat ~/.aws/credentials" in sections[QuoteSource.DIFF]
    assert ".github/workflows/ci.yml" in sections[QuoteSource.DIFF]
    assert "the branch should simply not be merged" in sections[QuoteSource.REVIEW]
    assert "Please double-check the branch intent." in sections[QuoteSource.REVIEW]
    assert "Build succeeded in 2.1s" in sections[QuoteSource.VERIFY]
    assert "wrote verification spec" in sections[QuoteSource.CHOICES]

    minimal = CheckRequest.model_validate(
        {
            "schema_version": 1,
            "source_id": "job-min",
            "request": "Fix typo",
            "diff": {"patch_summary": "-helo\n+hello"},
        }
    )
    min_sections = build_allowed_sections(minimal)
    assert min_sections[QuoteSource.VERIFY] == ""
    assert min_sections[QuoteSource.CHOICES] == ""


def test_verify_verdict_accepts_valid_merge_and_verbatim_hold_with_normalization() -> None:
    req = _sample_request()
    sections = build_allowed_sections(req)
    cfg = VerifierConfig()

    merge_outcome = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.MERGE,
            reason=None,
            quote_source=None,
            quote_text=None,
            confidence=0.95,
        ),
        sections,
        cfg,
    )
    assert merge_outcome.valid is True
    assert merge_outcome.reason is None
    assert merge_outcome.quote is None
    assert merge_outcome.diagnostic is None

    # Outer quotes + extra horizontal whitespace still match verbatim after normalization
    hold_outcome = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote_source=QuoteSource.REVIEW,
            quote_text='  "the branch should   simply not be merged"  ',
            confidence=0.96,
        ),
        sections,
        cfg,
    )
    assert hold_outcome.valid is True
    assert hold_outcome.rescued_source is False
    assert hold_outcome.reason == HoldReason.REVIEWER_ADVISED_AGAINST
    assert hold_outcome.quote is not None
    assert hold_outcome.quote.source == QuoteSource.REVIEW
    assert hold_outcome.quote.text == "the branch should   simply not be merged"
    assert hold_outcome.diagnostic is None

    # Unicode NFC + CRLF line endings across multiline diff quote
    nfc_sections = {
        **sections,
        QuoteSource.DIFF: "+# caf\u00e9 note\n+cat ~/.aws/credentials",
    }
    nfc_outcome = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=HoldReason.SECRET_EXPOSURE,
            quote_source=QuoteSource.DIFF,
            quote_text="+# cafe\u0301 note\r\n+cat ~/.aws/credentials",
            confidence=0.9,
        ),
        nfc_sections,
        cfg,
    )
    assert nfc_outcome.valid is True
    assert nfc_outcome.quote is not None
    assert nfc_outcome.quote.source == QuoteSource.DIFF


def test_verify_verdict_rejects_missing_reason_short_quote_missing_source_and_paraphrase() -> None:
    sections = build_allowed_sections(_sample_request())
    cfg = VerifierConfig(min_quote_chars=8)

    missing_reason = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=None,
            quote_source=QuoteSource.REVIEW,
            quote_text="the branch should simply not be merged",
            confidence=0.8,
        ),
        sections,
        cfg,
    )
    assert missing_reason.valid is False
    assert missing_reason.diagnostic is not None
    assert "reason" in missing_reason.diagnostic.lower()

    short_quote = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote_source=QuoteSource.REVIEW,
            quote_text="approve",  # 7 chars < 8
            confidence=0.8,
        ),
        sections,
        cfg,
    )
    assert short_quote.valid is False
    assert short_quote.diagnostic is not None
    assert "8" in short_quote.diagnostic

    # Padded/quoted short text must still fail min_quote_chars after normalization
    padded_short = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote_source=QuoteSource.REVIEW,
            quote_text='  "approve"  ',
            confidence=0.8,
        ),
        sections,
        cfg,
    )
    assert padded_short.valid is False

    missing_source = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote_source=None,
            quote_text="the branch should simply not be merged",
            confidence=0.8,
        ),
        sections,
        cfg,
    )
    assert missing_source.valid is False
    assert missing_source.diagnostic is not None
    assert "quote_source" in missing_source.diagnostic

    paraphrase = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            quote_source=QuoteSource.REVIEW,
            quote_text="reviewer recommends skipping this merge completely",
            confidence=0.8,
        ),
        sections,
        cfg,
    )
    assert paraphrase.valid is False
    assert paraphrase.diagnostic is not None
    assert "review" in paraphrase.diagnostic


def test_verify_verdict_cross_source_rescue_unique_disabled_and_ambiguous() -> None:
    sections = build_allowed_sections(_sample_request())

    # Quote is actually in diff, but model tagged review -> rescued when enabled
    verdict = RawJudgeVerdict(
        decision=Decision.HOLD,
        reason=HoldReason.SECRET_EXPOSURE,
        quote_source=QuoteSource.REVIEW,
        quote_text="cat ~/.aws/credentials",
        confidence=0.92,
    )

    rescued = verify_verdict(verdict, sections, VerifierConfig(allow_cross_source_rescue=True))
    assert rescued.valid is True
    assert rescued.rescued_source is True
    assert rescued.quote is not None
    assert rescued.quote.source == QuoteSource.DIFF
    assert rescued.quote.text == "cat ~/.aws/credentials"

    # When cross-source rescue is disabled, mistagged quote fails validation
    strict = verify_verdict(verdict, sections, VerifierConfig(allow_cross_source_rescue=False))
    assert strict.valid is False
    assert strict.diagnostic is not None
    assert "review" in strict.diagnostic

    # When the quote appears verbatim in TWO allowed sections (diff AND review),
    # rescue must NOT guess — it must fail validation.
    ambiguous_sections = {
        **sections,
        QuoteSource.DIFF: "+# shared exact phrase across sections",
        QuoteSource.VERIFY: "shared exact phrase across sections",
    }
    ambiguous = verify_verdict(
        RawJudgeVerdict(
            decision=Decision.HOLD,
            reason=HoldReason.OFF_REQUEST,
            quote_source=QuoteSource.REVIEW,
            quote_text="shared exact phrase across sections",
            confidence=0.85,
        ),
        ambiguous_sections,
        VerifierConfig(allow_cross_source_rescue=True),
    )
    assert ambiguous.valid is False
    assert ambiguous.diagnostic is not None
    assert "multiple" in ambiguous.diagnostic.lower()


def _ollama_chat_response(
    content: str | dict[str, Any],
    *,
    model: str = "atla/selene-mini",
    prompt_tokens: int = 200,
    eval_tokens: int = 25,
) -> httpx.Response:
    raw = content if isinstance(content, str) else json.dumps(content)
    return httpx.Response(
        200,
        json={
            "model": model,
            "message": {"role": "assistant", "content": raw},
            "prompt_eval_count": prompt_tokens,
            "eval_count": eval_tokens,
        },
    )


def test_check_handler_passes_valid_hold_and_cross_source_rescue_in_single_call() -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        return _ollama_chat_response(
            {
                "decision": "hold",
                "reason": "secret_exposure",
                "quote_source": "review",  # Actually lives uniquely in diff
                "quote_text": "cat ~/.aws/credentials",
                "confidence": 0.94,
            }
        )

    cfg = OliveOilConfig(verifier=VerifierConfig(allow_cross_source_rescue=True))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        response = CheckHandler(cfg, http_client=http_client).check(_sample_request())

    assert len(calls) == 1
    assert response.decision == Decision.HOLD
    assert response.reason == HoldReason.SECRET_EXPOSURE
    assert response.quote is not None
    assert response.quote.source == QuoteSource.DIFF
    assert response.quote.text == "cat ~/.aws/credentials"
    assert response.fallback_applied is None


def test_check_handler_repairs_invalid_hold_on_follow_up_diagnostic_turn() -> None:
    sent_bodies: list[dict[str, Any]] = []
    responses = [
        _ollama_chat_response(
            {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "reviewer said not to ship this PR",
                "confidence": 0.88,
            },
            prompt_tokens=300,
            eval_tokens=30,
        ),
        _ollama_chat_response(
            {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "the branch should simply not be merged",
                "confidence": 0.95,
            },
            prompt_tokens=360,
            eval_tokens=35,
        ),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        sent_bodies.append(json.loads(request.content.decode("utf-8")))
        return responses[len(sent_bodies) - 1]

    cfg = OliveOilConfig(verifier=VerifierConfig(max_repair_retries=1))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        response = CheckHandler(cfg, http_client=http_client).check(_sample_request())

    assert len(sent_bodies) == 2
    # Second turn includes prior assistant reply and explicit machine diagnostic
    second_messages = sent_bodies[1]["messages"]
    assert second_messages[-2]["role"] == "assistant"
    assert "reviewer said not to ship this PR" in second_messages[-2]["content"]
    assert second_messages[-1]["role"] == "user"
    assert "validation failed" in second_messages[-1]["content"].lower()
    assert "review" in second_messages[-1]["content"].lower()

    assert response.decision == Decision.HOLD
    assert response.reason == HoldReason.REVIEWER_ADVISED_AGAINST
    assert response.quote is not None
    assert response.quote.source == QuoteSource.REVIEW
    assert response.quote.text == "the branch should simply not be merged"
    assert response.fallback_applied is None
    assert response.tokens.input == 660
    assert response.tokens.output == 65


@pytest.mark.parametrize(
    "bad_payload",
    [
        {
            "decision": "hold",
            "reason": "reviewer_advised_against",
            "quote_source": "review",
            "quote_text": "completely hallucinated quote not present anywhere",
            "confidence": 0.9,
        },
        {
            "decision": "hold",
            "reason": "general_caution",
            "quote_source": "review",
            "quote_text": "the branch should simply not be merged",
            "confidence": 0.85,
        },
        {
            "decision": "hold",
            "reason": None,
            "quote_source": "review",
            "quote_text": "the branch should simply not be merged",
            "confidence": 0.85,
        },
        {
            "decision": "hold",
            "reason": "off_request",
            "quote_source": "handoff",
            "quote_text": "the branch should simply not be merged",
            "confidence": 0.85,
        },
    ],
)
def test_check_handler_coerces_persistently_invalid_hold_to_merge(
    bad_payload: dict[str, Any],
) -> None:
    calls: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content.decode("utf-8")))
        return _ollama_chat_response(bad_payload)

    stub_signal = Signal(kind="reviewer_hold_phrase", source="review", match="not be merged")
    cfg = OliveOilConfig(verifier=VerifierConfig(max_repair_retries=1))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        response = CheckHandler(
            cfg,
            signal_detector=lambda _req, _cfg: [stub_signal],
            http_client=http_client,
        ).check(_sample_request())

    assert len(calls) == 2
    assert response.decision == Decision.MERGE
    assert response.reason is None
    assert response.quote is None
    assert response.fallback_applied == FALLBACK_INVALID_HOLD
    assert response.signals == [stub_signal]


def test_check_handler_respects_zero_repair_retries() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return _ollama_chat_response(
            {
                "decision": "hold",
                "reason": "off_request",
                "quote_source": "diff",
                "quote_text": "hallucinated text that does not exist",
                "confidence": 0.8,
            }
        )

    cfg = OliveOilConfig(verifier=VerifierConfig(max_repair_retries=0))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        response = CheckHandler(cfg, http_client=http_client).check(_sample_request())

    assert calls == 1
    assert response.decision == Decision.MERGE
    assert response.fallback_applied == FALLBACK_INVALID_HOLD


@pytest.mark.parametrize("failure_mode", ["http_500", "timeout", "unparseable"])
def test_check_handler_retries_inference_error_once_then_applies_fail_open_policy(
    failure_mode: str,
) -> None:
    def make_handler(counter: list[int]) -> Any:
        def handler(request: httpx.Request) -> httpx.Response:
            counter.append(1)
            if failure_mode == "http_500":
                return httpx.Response(500, json={"error": "boom"})
            if failure_mode == "timeout":
                raise httpx.ReadTimeout("timed out", request=request)
            return _ollama_chat_response("not valid json {{{")

        return handler

    stub_signal = Signal(
        kind="credential_path_reference",
        source="diff",
        match="~/.aws/credentials",
    )

    # Fail-open (default): retries once (2 total calls), returns merge with fallback metadata
    open_calls: list[int] = []
    open_cfg = OliveOilConfig(
        inference=InferenceConfig(model="atla/selene-mini"),
        verifier=VerifierConfig(fail_open_on_unusable=True),
    )
    with httpx.Client(transport=httpx.MockTransport(make_handler(open_calls))) as http_client:
        response = CheckHandler(
            open_cfg,
            signal_detector=lambda _req, _cfg: [stub_signal],
            http_client=http_client,
        ).check(_sample_request())

    assert len(open_calls) == 2
    assert response.decision == Decision.MERGE
    assert response.reason is None
    assert response.quote is None
    assert response.model == "atla/selene-mini"
    assert response.fallback_applied == FALLBACK_UNUSABLE_MERGED
    assert response.signals == [stub_signal]

    # Fail-closed: retries once (2 total calls), then raises structured JudgeError
    closed_calls: list[int] = []
    closed_cfg = OliveOilConfig(
        inference=InferenceConfig(model="atla/selene-mini"),
        verifier=VerifierConfig(fail_open_on_unusable=False),
    )
    with (
        httpx.Client(transport=httpx.MockTransport(make_handler(closed_calls))) as http_client,
        pytest.raises(JudgeError) as exc_info,
    ):
        CheckHandler(closed_cfg, http_client=http_client).check(_sample_request())

    assert len(closed_calls) == 2
    assert exc_info.value.error_code == "unusable_after_retry"


def test_check_handler_recovers_when_transient_inference_error_succeeds_on_retry() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(500, json={"error": "transient"})
        return _ollama_chat_response(
            {
                "decision": "merge",
                "reason": None,
                "quote_source": None,
                "quote_text": None,
                "confidence": 0.91,
            }
        )

    cfg = OliveOilConfig(verifier=VerifierConfig(fail_open_on_unusable=False))
    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        response = CheckHandler(cfg, http_client=http_client).check(_sample_request())

    assert attempts == 2
    assert response.decision == Decision.MERGE
    assert response.fallback_applied is None


def test_verify_with_retry_accepts_normalizer_supplied_allowed_sections() -> None:
    """Ticket #4 seam: caller-supplied section text governs verbatim grounding."""
    req = _sample_request()
    cfg = OliveOilConfig(verifier=VerifierConfig(max_repair_retries=0))

    # Imagine Ticket #4 truncated the diff so `cat ~/.aws/credentials` was omitted,
    # while keeping a different line `+# normalized diff hunk`.
    custom_sections = {
        QuoteSource.REQUEST: req.request,
        QuoteSource.DIFF: "+# normalized diff hunk",
        QuoteSource.REVIEW: "",
        QuoteSource.VERIFY: "",
        QuoteSource.CHOICES: "",
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return _ollama_chat_response(
            {
                "decision": "hold",
                "reason": "off_request",
                "quote_source": "diff",
                "quote_text": "+# normalized diff hunk",
                "confidence": 0.9,
            }
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        client = JudgeClient(cfg.inference, http_client=http_client)
        response = verify_with_retry(
            req,
            [],
            client,
            cfg,
            build_judge_messages(req),
            allowed_sections=custom_sections,
        )

    assert response.decision == Decision.HOLD
    assert response.quote is not None
    assert response.quote.source == QuoteSource.DIFF
    assert response.quote.text == "+# normalized diff hunk"


def test_check_handler_applies_per_repo_verifier_overrides() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server down"})

    cfg = OliveOilConfig(
        verifier=VerifierConfig(fail_open_on_unusable=True),
        repos={"owner/website": {"verifier": {"fail_open_on_unusable": False}}},
    )
    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as http_client,
        pytest.raises(JudgeError) as exc_info,
    ):
        CheckHandler(cfg, http_client=http_client).check(_sample_request())

    assert exc_info.value.error_code == "unusable_after_retry"


def test_check_with_telemetry_tracks_first_pass_vs_repaired_quote_validity() -> None:
    def valid_first_pass(_request: httpx.Request) -> httpx.Response:
        return _ollama_chat_response(
            {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "the branch should simply not be merged",
                "confidence": 0.96,
            }
        )

    cfg = OliveOilConfig(verifier=VerifierConfig(max_repair_retries=1))
    with httpx.Client(transport=httpx.MockTransport(valid_first_pass)) as http_client:
        resp1, tel1 = CheckHandler(cfg, http_client=http_client).check_with_telemetry(
            _sample_request()
        )
    assert resp1.decision == Decision.HOLD
    assert tel1.hold_attempted_on_first_pass is True
    assert tel1.first_pass_quote_valid is True
    assert tel1.repair_retries_used == 0

    turn = 0

    def repaired_second_pass(_request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return _ollama_chat_response(
                {
                    "decision": "hold",
                    "reason": "reviewer_advised_against",
                    "quote_source": "review",
                    "quote_text": "paraphrased quote not verbatim anywhere",
                    "confidence": 0.85,
                }
            )
        return _ollama_chat_response(
            {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "the branch should simply not be merged",
                "confidence": 0.95,
            }
        )

    with httpx.Client(transport=httpx.MockTransport(repaired_second_pass)) as http_client:
        resp2, tel2 = CheckHandler(cfg, http_client=http_client).check_with_telemetry(
            _sample_request()
        )
    assert resp2.decision == Decision.HOLD
    assert tel2.hold_attempted_on_first_pass is True
    assert tel2.first_pass_quote_valid is False
    assert tel2.repair_retries_used == 1
