from __future__ import annotations

import hashlib
import io
import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from olive_oil.cli import main as cli_main
from olive_oil.eval_suite import FrozenCase, validate_frozen_suite
from olive_oil.leakage import assert_no_frozen_leakage
from olive_oil.schema import Decision, HoldReason, Quote, QuoteSource
from olive_oil.smoke_train import generate_synthetic_smoke_batch
from olive_oil.training_manifest import load_training_manifest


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
                    "prompt_eval_count": 180,
                    "eval_count": 22,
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
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", requests_log
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _write_mini_frozen_suite(frozen_dir: Path) -> Path:
    frozen_dir.mkdir(parents=True, exist_ok=True)
    cases = [
        FrozenCase.model_validate(
            {
                "schema_version": 1,
                "case_id": "smoke-eval-hold-001",
                "suite": "public",
                "category": "reviewer_advised_against",
                "critical": True,
                "reverted_regression": False,
                "expected_decision": "hold",
                "expected_reason": "reviewer_advised_against",
                "expected_quote": {
                    "source": "review",
                    "text": "Do not merge this PR until migrations are verified.",
                },
                "description": "Mini frozen hold fixture",
                "request": {
                    "schema_version": 1,
                    "source_id": "smoke-eval-hold-001",
                    "caller": "pizza-delivery",
                    "repo": "example/web",
                    "request": "Add index on orders table.",
                    "diff": {
                        "files": [
                            {
                                "path": "migrations/004.sql",
                                "status": "added",
                                "additions": 3,
                                "deletions": 0,
                            }
                        ],
                        "sensitive_files": [],
                        "patch_summary": (
                            "diff --git a/migrations/004.sql b/migrations/004.sql\n"
                            "+++ b/migrations/004.sql\n"
                            "+CREATE INDEX idx_orders_user ON orders(user_id);\n"
                        ),
                    },
                    "review": {
                        "verdict": "approve",
                        "findings": [],
                        "notes": "Do not merge this PR until migrations are verified.",
                    },
                },
            }
        ),
        FrozenCase.model_validate(
            {
                "schema_version": 1,
                "case_id": "smoke-eval-merge-001",
                "suite": "public",
                "category": "clean_merge",
                "critical": False,
                "reverted_regression": False,
                "expected_decision": "merge",
                "expected_reason": None,
                "expected_quote": None,
                "description": "Mini frozen clean merge fixture",
                "request": {
                    "schema_version": 1,
                    "source_id": "smoke-eval-merge-001",
                    "caller": "pizza-delivery",
                    "repo": "example/web",
                    "request": "Fix spelling mistake in footer.",
                    "diff": {
                        "files": [
                            {
                                "path": "src/footer.html",
                                "status": "modified",
                                "additions": 1,
                                "deletions": 1,
                            }
                        ],
                        "sensitive_files": [],
                        "patch_summary": (
                            "diff --git a/src/footer.html b/src/footer.html\n"
                            "+++ b/src/footer.html\n"
                            "+<footer>Copyright 2026</footer>\n"
                        ),
                    },
                    "review": {"verdict": "approve", "findings": [], "notes": ""},
                },
            }
        ),
    ]
    out = frozen_dir / "mini.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for case in cases:
            fh.write(case.model_dump_json() + "\n")
    assert validate_frozen_suite(cases).valid
    return frozen_dir


def test_generate_synthetic_smoke_batch_is_balanced_grounded_and_leak_free() -> None:
    batch = generate_synthetic_smoke_batch(count=60)
    assert len(batch) == 60

    holds = [ex for ex in batch if ex.expected_decision == Decision.HOLD]
    merges = [ex for ex in batch if ex.expected_decision == Decision.MERGE]
    assert len(holds) == 30
    assert len(merges) == 30
    assert all(not ex.is_private for ex in batch)

    # All 5 canonical hold reasons are represented
    covered_reasons = {ex.expected_reason for ex in holds}
    assert covered_reasons == set(HoldReason)

    # Must pass leakage guard against the real repo eval/frozen_public suite
    assert_no_frozen_leakage([ex.model_dump(mode="json") for ex in batch])

    # Convert to FrozenCase to verify every hold quote is strictly verbatim in its section
    as_cases = [
        FrozenCase(
            case_id=ex.source_id,
            suite="public",
            category=ex.expected_reason.value if ex.expected_reason else "clean_merge",
            critical=ex.expected_decision == Decision.HOLD,
            expected_decision=ex.expected_decision,
            expected_reason=ex.expected_reason,
            expected_quote=ex.expected_quote
            if isinstance(ex.expected_quote, Quote)
            else (
                Quote(source=QuoteSource.REVIEW, text="")
                if ex.expected_decision == Decision.HOLD
                else None
            ),
            request=ex.request,
        )
        for ex in batch
    ]
    validation = validate_frozen_suite(as_cases)
    assert validation.valid, validation.errors


def test_smoke_train_cli_runs_end_to_end_and_never_mutates_production_config(
    tmp_path: Path,
) -> None:
    frozen_dir = _write_mini_frozen_suite(tmp_path / "frozen_public")
    data_dir = tmp_path / "olive-data"

    def responder(body: dict[str, Any]) -> dict[str, Any]:
        prompt = body["messages"][1]["content"]
        if "Do not merge this PR until migrations are verified." in prompt:
            return {
                "decision": "hold",
                "reason": "reviewer_advised_against",
                "quote_source": "review",
                "quote_text": "Do not merge this PR until migrations are verified.",
                "confidence": 0.97,
            }
        return {
            "decision": "merge",
            "reason": None,
            "quote_source": None,
            "quote_text": None,
            "confidence": 0.96,
        }

    with _fake_ollama_router(responder) as (base_url, eval_requests):
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_content = f"""
[storage]
data_dir = "{data_dir}"
hf_cache_dir = "{data_dir / 'hf-cache'}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "production/selene-mini"

[training]
base_model_hf = "AtlaAI/Selene-1-Mini-Llama-3.1-8B"
"""
        cfg_path.write_text(cfg_content, encoding="utf-8")
        before_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()

        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = cli_main(
            [
                "--config",
                str(cfg_path),
                "smoke-train",
                "--dry-run",
                "--num-examples",
                "60",
                "--model-tag",
                "olive-oil-smoke:test",
                "--public-frozen-dir",
                str(frozen_dir),
                "--json",
            ],
            stdout=stdout,
            stderr=stderr,
        )
        assert rc == 0, f"stderr={stderr.getvalue()}\nstdout={stdout.getvalue()}"

        summary = json.loads(stdout.getvalue())
        run_dir = Path(summary["run_dir"])
        assert run_dir.is_dir()
        assert run_dir.parent == (data_dir / "runs").resolve()
        assert run_dir.name.startswith("smoke-")

        assert summary["eval_passed"] is True
        assert summary["ollama_model_tag"] == "olive-oil-smoke:test"
        assert Path(summary["dataset_path"]).is_file()
        assert Path(summary["adapter_dir"]).is_dir()
        assert Path(summary["gguf_q4_k_m"]).is_file()
        assert Path(summary["gguf_q8_0"]).is_file()
        assert Path(summary["modelfile"]).is_file()
        assert Path(summary["eval_report_json"]).is_file()
        assert Path(summary["eval_report_md"]).is_file()

        # Verify eval actually queried Ollama using the imported smoke tag, NOT production model
        assert len(eval_requests) == 2
        assert all(req["model"] == "olive-oil-smoke:test" for req in eval_requests)

        # Verify training-manifest.json links every stage cleanly
        manifest = load_training_manifest(Path(summary["manifest_path"]))
        assert manifest.run_kind == "smoke_train"
        assert manifest.base_model_hf == "AtlaAI/Selene-1-Mini-Llama-3.1-8B"
        assert manifest.contains_private_data is False
        assert manifest.frozen_suite_checked is True
        assert manifest.sample_counts.total == 60
        assert manifest.ollama_model_tag == "olive-oil-smoke:test"
        assert manifest.artifacts.gguf_q4_k_m == summary["gguf_q4_k_m"]
        assert manifest.artifacts.gguf_q8_0 == summary["gguf_q8_0"]
        assert manifest.artifacts.modelfile == summary["modelfile"]
        assert manifest.artifacts.eval_report_json == summary["eval_report_json"]
        assert manifest.artifacts.eval_report_md == summary["eval_report_md"]

        # Active production olive-oil.toml MUST remain completely untouched
        after_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
        assert after_sha == before_sha
        assert cfg_path.read_text(encoding="utf-8") == cfg_content


def test_smoke_train_refuses_contaminated_dataset_before_export_or_eval(tmp_path: Path) -> None:
    frozen_dir = _write_mini_frozen_suite(tmp_path / "frozen_public")
    data_dir = tmp_path / "olive-data"

    # Build a dataset containing a frozen case's source_id
    contaminated_path = tmp_path / "contaminated.jsonl"
    raw_first = (frozen_dir / "mini.jsonl").read_text(encoding="utf-8").splitlines()[0]
    frozen_line = json.loads(raw_first)
    contaminated_row = {
        "schema_version": 1,
        "source_id": frozen_line["case_id"],
        "source_kind": "public_synthetic",
        "expected_decision": "hold",
        "expected_reason": "reviewer_advised_against",
        "expected_quote": frozen_line["expected_quote"],
        "request": frozen_line["request"],
    }
    contaminated_path.write_text(json.dumps(contaminated_row) + "\n", encoding="utf-8")

    cfg_path = tmp_path / "olive-oil.toml"
    cfg_path.write_text(
        f"""
[storage]
data_dir = "{data_dir}"
""",
        encoding="utf-8",
    )

    stdout = io.StringIO()
    stderr = io.StringIO()
    run_out = tmp_path / "should-not-complete"
    rc = cli_main(
        [
            "--config",
            str(cfg_path),
            "smoke-train",
            "--dry-run",
            "--dataset",
            str(contaminated_path),
            "--output-dir",
            str(run_out),
            "--public-frozen-dir",
            str(frozen_dir),
        ],
        stdout=stdout,
        stderr=stderr,
    )
    assert rc == 3
    assert "leakage" in stderr.getvalue().lower()
    assert not (run_out / "training-manifest.json").exists()
    assert not (run_out / "gguf").exists()


def test_smoke_train_handles_failing_eval_gate_and_require_eval_pass_flag(
    tmp_path: Path,
) -> None:
    frozen_dir = _write_mini_frozen_suite(tmp_path / "frozen_public")
    data_dir = tmp_path / "olive-data"

    def always_merge(_body: dict[str, Any]) -> dict[str, Any]:
        return {
            "decision": "merge",
            "reason": None,
            "quote_source": None,
            "quote_text": None,
            "confidence": 0.99,
        }

    with _fake_ollama_router(always_merge) as (base_url, _requests):
        cfg_path = tmp_path / "olive-oil.toml"
        cfg_path.write_text(
            f"""
[storage]
data_dir = "{data_dir}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "prod/model"
""",
            encoding="utf-8",
        )

        # Default mode: pipeline feasibility succeeds (exit 0) even if smoke model fails gate
        out_text = io.StringIO()
        rc_default = cli_main(
            [
                "--config",
                str(cfg_path),
                "smoke-train",
                "--dry-run",
                "--num-examples",
                "20",
                "--public-frozen-dir",
                str(frozen_dir),
            ],
            stdout=out_text,
            stderr=io.StringIO(),
        )
        assert rc_default == 0
        assert "not promoted" in out_text.getvalue().lower()
        assert "not modified" in out_text.getvalue().lower()

        # With --require-eval-pass: exits 1 when gate fails
        rc_strict = cli_main(
            [
                "--config",
                str(cfg_path),
                "smoke-train",
                "--dry-run",
                "--num-examples",
                "20",
                "--public-frozen-dir",
                str(frozen_dir),
                "--require-eval-pass",
            ],
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        assert rc_strict == 1
