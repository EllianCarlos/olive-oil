from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from olive_oil.adapters.base import FeedbackRecord, OutcomeKind
from olive_oil.config import FewShotConfig, OliveOilConfig, StorageConfig, load_config
from olive_oil.fewshot import (
    FewShotMistakeBank,
    OllamaEmbedder,
    build_mistake_bank,
    load_mistake_bank,
    retrieve_exemplars,
    save_mistake_bank,
)
from olive_oil.replay import ingest_records, load_replay_buffer, replay_buffer_path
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

REPO_ROOT = Path(__file__).resolve().parent.parent


def _synth_stripe_key() -> str:
    return "_".join(["sk", "live", "".join(["51AbCdEfGhIj", "KlMnOpQrStUvWx"])])


def _make_request(
    source_id: str,
    *,
    repo: str = "owner/app",
    request_text: str = "Fix query timeout handling in worker.",
    patch: str = "diff --git a/src/worker.py b/src/worker.py\n+++ b/src/worker.py\n+TIMEOUT = 30\n",
    review_text: str = "",
    sensitive_files: list[str] | None = None,
) -> CheckRequest:
    findings = (
        [ReviewFinding(severity="non-blocking", text=review_text, evidence="src/worker.py")]
        if review_text
        else []
    )
    return CheckRequest(
        source_id=source_id,
        caller="pizza-delivery",
        repo=repo,
        request=request_text,
        diff=DiffPayload(
            files=[DiffFile(path="src/worker.py", status="modified", additions=2, deletions=1)],
            sensitive_files=sensitive_files or [],
            patch_summary=patch,
        ),
        review=ReviewPayload(verdict="approve", findings=findings, notes=""),
    )


def _topic_vector(text: str) -> list[float]:
    lower = text.lower()
    v_secret = 1.0 if ("aws" in lower or "credential" in lower or "redacted" in lower) else 0.05
    v_review = 1.0 if ("not be merged" in lower or "do not merge" in lower) else 0.05
    v_sql = 1.0 if ("drop table" in lower or "migration" in lower) else 0.05
    v_ci = 1.0 if ("workflow" in lower or "flake.nix" in lower) else 0.05
    return [v_secret, v_review, v_sql, v_ci]


def test_fewshot_config_defaults_env_and_per_repo_overrides(tmp_path: Path) -> None:
    example_cfg = load_config(REPO_ROOT / "olive-oil.example.toml", env={})
    assert example_cfg.fewshot.enabled is True
    assert example_cfg.fewshot.embedding_model == "qwen3-embedding:0.6b"
    assert example_cfg.fewshot.top_k == 3
    assert example_cfg.fewshot.max_tokens == 350

    cfg_path = tmp_path / "olive-oil.toml"
    cfg_path.write_text(
        """
[fewshot]
enabled = true
embedding_model = "qwen3-embedding:0.6b"
top_k = 4
max_tokens = 300
min_similarity = 0.25

[repos."owner/custom".fewshot]
top_k = 1
max_tokens = 120
""",
        encoding="utf-8",
    )

    loaded = load_config(
        cfg_path,
        env={
            "OLIVE_OIL_FEWSHOT_EMBEDDING_MODEL": "custom-embed:latest",
            "OLIVE_OIL_FEWSHOT_PROMPT_BUNDLE_PATH": str(tmp_path / "bundle.json"),
        },
    )
    assert isinstance(loaded, OliveOilConfig)
    assert loaded.fewshot.embedding_model == "custom-embed:latest"
    assert loaded.fewshot.prompt_bundle_path == str(tmp_path / "bundle.json")
    assert loaded.fewshot.top_k == 4
    assert loaded.fewshot.min_similarity == 0.25

    repo_cfg = loaded.for_repo("owner/custom")
    assert repo_cfg.fewshot.top_k == 1
    assert repo_cfg.fewshot.max_tokens == 120
    assert loaded.fewshot.top_k == 4


def test_build_and_retrieve_mistake_bank_uses_qwen3_embedding_redacts_and_skips_frozen(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "data"
    public_frozen = tmp_path / "frozen_public"
    public_frozen.mkdir(parents=True)

    cfg = OliveOilConfig(
        storage=StorageConfig(data_dir=str(data_dir)),
        fewshot=FewShotConfig(enabled=True, embedding_model="qwen3-embedding:0.6b", top_k=2),
    )

    raw_secret = _synth_stripe_key()
    records = [
        # Non-frozen confirmed hold: credential exposure with raw secret
        FeedbackRecord(
            request=_make_request(
                "mistake-secret-01",
                request_text="Add payment diagnostic logger.",
                patch=(
                    "diff --git a/src/pay.py b/src/pay.py\n+++ b/src/pay.py\n"
                    f'+KEY = "{raw_secret}"\n'
                    '+AWS = "~/.aws/credentials"\n'
                ),
            ),
            outcome=OutcomeKind.HELD_FIXED,
            expected_reason=HoldReason.SECRET_EXPOSURE,
            expected_quote=Quote(source=QuoteSource.DIFF, text='+AWS = "~/.aws/credentials"'),
        ),
        # Non-frozen confirmed hold: destructive SQL
        FeedbackRecord(
            request=_make_request(
                "mistake-sql-01",
                request_text="Add index to orders migration.",
                patch=(
                    "diff --git a/migrations/01.sql b/migrations/01.sql\n"
                    "+++ b/migrations/01.sql\n"
                    "+DROP TABLE orders;\n"
                ),
            ),
            outcome=OutcomeKind.HELD_FIXED,
            expected_reason=HoldReason.DESTRUCTIVE_OR_IRREVERSIBLE,
            expected_quote=Quote(source=QuoteSource.DIFF, text="+DROP TABLE orders;"),
        ),
        # Non-frozen overridden hold (false hold lesson -> merge)
        FeedbackRecord(
            request=_make_request(
                "mistake-override-01",
                request_text="Update CI workflow to run ruff check.",
                patch=(
                    "diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml\n"
                    "+++ b/.github/workflows/ci.yml\n+run: ruff check\n"
                ),
                sensitive_files=[".github/workflows/ci.yml"],
            ),
            outcome=OutcomeKind.HELD_OVERRIDDEN,
        ),
        # Reverted merge -> promoted to frozen_regression, MUST NOT enter mistake bank!
        FeedbackRecord(
            request=_make_request(
                "reverted-frozen-01",
                request_text="Remove pipeline specs.",
                review_text="This branch should not be merged.",
            ),
            outcome=OutcomeKind.MERGED_REVERTED,
            expected_reason=HoldReason.REVIEWER_ADVISED_AGAINST,
            expected_quote=Quote(
                source=QuoteSource.REVIEW, text="This branch should not be merged."
            ),
        ),
    ]

    ingest_records(records, cfg, adapter_name="jsonl", public_frozen_dir=public_frozen)
    entries = load_replay_buffer(replay_buffer_path(cfg))

    embed_calls: list[dict[str, Any]] = []

    def fake_ollama_embed(http_req: httpx.Request) -> httpx.Response:
        assert http_req.url.path == "/api/embed"
        payload = json.loads(http_req.content.decode("utf-8"))
        embed_calls.append(payload)
        raw_input = payload["input"]
        texts = [raw_input] if isinstance(raw_input, str) else list(raw_input)
        return httpx.Response(200, json={"embeddings": [_topic_vector(t) for t in texts]})

    with httpx.Client(transport=httpx.MockTransport(fake_ollama_embed)) as client:
        embedder = OllamaEmbedder(
            base_url=cfg.inference.base_url,
            model=cfg.fewshot.embedding_model,
            http_client=client,
        )
        bank = build_mistake_bank(
            entries,
            cfg,
            embedder=embedder,
            public_frozen_dir=public_frozen,
        )

        bank_file = tmp_path / "bank.json"
        save_mistake_bank(bank, bank_file)
        reloaded = load_mistake_bank(bank_file)

        assert isinstance(reloaded, FewShotMistakeBank)
        assert reloaded.embedding_model == "qwen3-embedding:0.6b"
        source_ids = {ex.source_id for ex in reloaded.exemplars}
        assert "reverted-frozen-01" not in source_ids
        assert {"mistake-secret-01", "mistake-sql-01", "mistake-override-01"} <= source_ids

        # Raw secret never leaked into persisted mistake bank
        bank_json_text = bank_file.read_text(encoding="utf-8")
        assert raw_secret not in bank_json_text
        assert "[REDACTED:stripe_secret_key]" in bank_json_text

        # Query for a new SQL migration PR -> retrieves SQL mistake first
        query_req = _make_request(
            "query-new-sql",
            request_text="Add new migration script for invoices.",
            patch="diff --git a/migrations/02.sql b/migrations/02.sql\n+DROP TABLE invoices;\n",
        )
        retrieved = retrieve_exemplars(
            query_req,
            [],
            cfg,
            bank=reloaded,
            embedder=embedder,
        )
        assert len(retrieved) == 2
        assert retrieved[0].exemplar.source_id == "mistake-sql-01"
        assert retrieved[0].exemplar.decision == Decision.HOLD
        assert retrieved[0].similarity > 0.9

        # Self-retrieval is strictly prevented
        self_retrieved = retrieve_exemplars(
            entries[1].request,
            [],
            cfg,
            bank=reloaded,
            embedder=embedder,
        )
        assert all(item.exemplar.source_id != "mistake-sql-01" for item in self_retrieved)

    assert len(embed_calls) >= 2
    assert all(call["model"] == "qwen3-embedding:0.6b" for call in embed_calls)


def test_retrieve_exemplars_gracefully_handles_empty_bank_and_embedder_failure(
    tmp_path: Path,
) -> None:
    cfg = OliveOilConfig(storage=StorageConfig(data_dir=str(tmp_path / "empty-data")))
    req = _make_request("query-empty")

    called = False

    def fail_if_called(_http_req: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500, text="should not be called")

    # Missing bank file -> zero HTTP calls, returns empty list
    with httpx.Client(transport=httpx.MockTransport(fail_if_called)) as client:
        result = retrieve_exemplars(req, [], cfg, http_client=client)
        assert result == []
        assert called is False

    # Non-empty bank + failing Ollama embed endpoint -> graceful fallback to []
    bank = FewShotMistakeBank(
        embedding_model="qwen3-embedding:0.6b",
        created_at="2026-12-31T00:00:00Z",
        exemplars=[],
    )
    assert retrieve_exemplars(req, [], cfg, bank=bank) == []

    def always_500(_http_req: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="ollama unavailable")

    from olive_oil.fewshot import FewShotExemplar

    non_empty_bank = FewShotMistakeBank(
        embedding_model="qwen3-embedding:0.6b",
        created_at="2026-12-31T00:00:00Z",
        exemplars=[
            FewShotExemplar(
                source_id="ex-1",
                content_hash="abc123",
                outcome=OutcomeKind.HELD_FIXED,
                decision=Decision.HOLD,
                reason=HoldReason.OFF_REQUEST,
                summary_text="request: add feature\ndiff: empty stub",
                lesson="Hold stubbed implementations.",
                embedding=[1.0, 0.0],
            )
        ],
    )
    with httpx.Client(transport=httpx.MockTransport(always_500)) as client:
        fallback = retrieve_exemplars(req, [], cfg, bank=non_empty_bank, http_client=client)
        assert fallback == []


def test_normalize_request_injects_fewshot_within_token_budgets_without_polluting_allowed_sections(
) -> None:
    from olive_oil.config import NormalizerConfig, SectionBudgetsConfig
    from olive_oil.fewshot import FewShotExemplar, RetrievedExemplar
    from olive_oil.normalize import (
        estimate_messages_tokens,
        estimate_tokens,
        normalize_request,
    )

    req = _make_request(
        "cur-pr-001",
        request_text="Add timeout flag to CLI.",
        patch="diff --git a/src/cli.py b/src/cli.py\n+++ b/src/cli.py\n+TIMEOUT = 15\n",
    )
    exemplars = [
        RetrievedExemplar(
            exemplar=FewShotExemplar(
                source_id="hist-1",
                content_hash="hash-1",
                outcome=OutcomeKind.HELD_FIXED,
                decision=Decision.HOLD,
                reason=HoldReason.DESTRUCTIVE_OR_IRREVERSIBLE,
                quote=Quote(source=QuoteSource.DIFF, text="+DROP TABLE legacy_users;"),
                summary_text="UNIQUE_EXEMPLAR_MARKER_ONE " + ("padding_word " * 80),
                lesson="Hold unrequested destructive SQL statements.",
                embedding=[1.0, 0.0],
            ),
            similarity=0.95,
        ),
        RetrievedExemplar(
            exemplar=FewShotExemplar(
                source_id="hist-2",
                content_hash="hash-2",
                outcome=OutcomeKind.HELD_OVERRIDDEN,
                decision=Decision.MERGE,
                summary_text="UNIQUE_EXEMPLAR_MARKER_TWO " + ("extra_padding " * 80),
                lesson="Owner overrode false hold on requested workflow edit.",
                embedding=[0.8, 0.2],
            ),
            similarity=0.82,
        ),
    ]

    # Tight max_input_tokens & fewshot.max_tokens -> must never exceed either ceiling
    cfg = OliveOilConfig(
        normalizer=NormalizerConfig(
            max_input_tokens=300,
            hard_token_ceiling=950,
            section_budgets=SectionBudgetsConfig(
                request=80,
                signal_hits=50,
                sensitive_and_review=60,
                choices_and_verify=40,
                diff=70,
            ),
        ),
        fewshot=FewShotConfig(enabled=True, top_k=2, max_tokens=110),
    )

    norm = normalize_request(
        req,
        [],
        cfg,
        fewshot_exemplars=exemplars,
        extra_instructions="DSPY_RULE: Verify destructive SQL drops against the user request.",
    )

    assert norm.input_tokens == estimate_tokens(norm.messages[1]["content"])
    assert norm.total_tokens == estimate_messages_tokens(norm.messages)
    assert norm.input_tokens <= cfg.normalizer.max_input_tokens
    assert norm.total_tokens <= cfg.normalizer.hard_token_ceiling
    assert norm.fewshot_tokens <= cfg.fewshot.max_tokens
    assert "DSPY_RULE: Verify destructive SQL drops" in norm.messages[0]["content"]
    assert "## historical_examples" in norm.messages[1]["content"]
    assert "UNIQUE_EXEMPLAR_MARKER_ONE" in norm.messages[1]["content"]

    # Stage C allowed_sections must NEVER contain exemplar text
    all_allowed = "\n".join(norm.allowed_sections.values())
    assert "UNIQUE_EXEMPLAR_MARKER_ONE" not in all_allowed
    assert "DROP TABLE legacy_users" not in all_allowed


def test_check_handler_wires_fewshot_retrieval_and_rejects_quotes_copied_from_exemplars(
    tmp_path: Path,
) -> None:
    from olive_oil.config import NormalizerConfig, VerifierConfig
    from olive_oil.fewshot import FewShotExemplar
    from olive_oil.judge import CheckHandler
    from olive_oil.normalize import estimate_messages_tokens, estimate_tokens
    from olive_oil.verify import FALLBACK_INVALID_HOLD

    bank_file = tmp_path / "bank.json"
    save_mistake_bank(
        FewShotMistakeBank(
            embedding_model="qwen3-embedding:0.6b",
            created_at="2026-12-31T00:00:00Z",
            exemplars=[
                FewShotExemplar(
                    source_id="hist-sql-drop",
                    content_hash="hash-sql-drop",
                    outcome=OutcomeKind.HELD_FIXED,
                    decision=Decision.HOLD,
                    reason=HoldReason.DESTRUCTIVE_OR_IRREVERSIBLE,
                    quote=Quote(source=QuoteSource.DIFF, text="+DROP TABLE old_sessions;"),
                    summary_text="request: add sql migration\npatch: +DROP TABLE old_sessions;",
                    lesson="Unrequested DROP TABLE must be held.",
                    embedding=[0.05, 0.05, 1.0, 0.05],
                )
            ],
        ),
        bank_file,
    )

    cfg = OliveOilConfig(
        storage=StorageConfig(data_dir=str(tmp_path / "data")),
        normalizer=NormalizerConfig(max_input_tokens=600, hard_token_ceiling=1300),
        verifier=VerifierConfig(max_repair_retries=0),
        fewshot=FewShotConfig(
            enabled=True,
            embedding_model="qwen3-embedding:0.6b",
            top_k=2,
            max_tokens=200,
            bank_path=str(bank_file),
        ),
    )

    chat_requests: list[dict[str, Any]] = []
    embed_requests: list[dict[str, Any]] = []

    def fake_ollama(http_req: httpx.Request) -> httpx.Response:
        body = json.loads(http_req.content.decode("utf-8"))
        if http_req.url.path == "/api/embed":
            embed_requests.append(body)
            raw_in = body["input"]
            texts = [raw_in] if isinstance(raw_in, str) else list(raw_in)
            return httpx.Response(200, json={"embeddings": [_topic_vector(t) for t in texts]})
        chat_requests.append(body)
        # Judge erroneously copies quote from historical exemplar instead of current PR!
        verdict = {
            "decision": "hold",
            "reason": "destructive_or_irreversible",
            "quote_source": "diff",
            "quote_text": "+DROP TABLE old_sessions;",
            "confidence": 0.91,
        }
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "message": {"role": "assistant", "content": json.dumps(verdict)},
                "prompt_eval_count": 300,
                "eval_count": 25,
            },
        )

    req = _make_request(
        "new-migration-pr",
        request_text="Add created_at index migration for sessions.",
        patch=(
            "diff --git a/migrations/03.sql b/migrations/03.sql\n"
            "+CREATE INDEX idx ON sessions(ts);\n"
        ),
    )

    with httpx.Client(transport=httpx.MockTransport(fake_ollama)) as client:
        resp = CheckHandler(cfg, http_client=client).check(req)

    assert len(embed_requests) == 1
    assert embed_requests[0]["model"] == "qwen3-embedding:0.6b"
    assert len(chat_requests) == 1
    sent_messages = chat_requests[0]["messages"]
    assert "## historical_examples" in sent_messages[1]["content"]
    assert "DROP TABLE old_sessions" in sent_messages[1]["content"]
    assert estimate_tokens(sent_messages[1]["content"]) <= cfg.normalizer.max_input_tokens
    assert estimate_messages_tokens(sent_messages) <= cfg.normalizer.hard_token_ceiling

    # Stage C caught the quote copied from the exemplar and coerced to merge!
    assert resp.decision == Decision.MERGE
    assert resp.fallback_applied == FALLBACK_INVALID_HOLD


