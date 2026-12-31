from __future__ import annotations

import io
import json
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from olive_oil.cli import main as cli_main
from olive_oil.doctor import (
    MIN_DATA_DIR_FREE_GIB,
    format_doctor_report,
    run_doctor,
)


@contextmanager
def _fake_ollama_tags_server(
    models: list[str],
    *,
    status_code: int = 200,
) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if status_code != 200:
                self.send_response(status_code)
                self.end_headers()
                self.wfile.write(b'{"error": "unavailable"}')
                return
            payload = json.dumps({"models": [{"name": m} for m in models]}).encode("utf-8")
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
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _disk_usage_gib(free_gib: float) -> Any:
    free_bytes = int(free_gib * (1024**3))
    total_bytes = max(free_bytes * 2, 100 * (1024**3))
    return shutil._ntuple_diskusage(total_bytes, total_bytes - free_bytes, free_bytes)


def _write_doctor_config(
    tmp_path: Path,
    *,
    base_url: str,
    data_dir: Path,
    model: str = "atla/selene-mini",
    provider: str = "aws",
) -> Path:
    cfg = tmp_path / "olive-oil.toml"
    cfg.write_text(
        f"""
[storage]
data_dir = "{data_dir}"
hf_cache_dir = "{data_dir / 'hf-cache'}"

[inference]
backend = "ollama"
base_url = "{base_url}"
model = "{model}"

[training]
provider = "{provider}"
""",
        encoding="utf-8",
    )
    return cfg


def test_doctor_passes_when_all_required_and_optional_checks_are_healthy(tmp_path: Path) -> None:
    data_dir = tmp_path / "olive-data" / "nested"
    with _fake_ollama_tags_server(["atla/selene-mini:latest", "qwen3.5:4b"]) as base_url:
        cfg_path = _write_doctor_config(tmp_path, base_url=base_url, data_dir=data_dir)
        report = run_doctor(
            config_path=cfg_path,
            env={
                "AWS_ACCESS_KEY_ID": "test-access-key",
                "AWS_SECRET_ACCESS_KEY": "test-secret-val",
                "HOME": str(tmp_path),
            },
            disk_usage_fn=lambda _p: _disk_usage_gib(64.0),
        )

    assert report.ok is True
    by_name = {c.name: c for c in report.checks}
    assert by_name["config"].status == "pass"
    assert by_name["ollama"].status == "pass"
    assert by_name["configured_model"].status == "pass"
    assert by_name["disk_space"].status == "pass"
    assert by_name["cloud_credentials"].status == "pass"

    rendered = format_doctor_report(report)
    assert "[PASS] config" in rendered
    assert "[PASS] ollama" in rendered
    assert "[PASS] disk_space" in rendered


def test_doctor_fails_when_data_dir_free_space_below_20_gib(tmp_path: Path) -> None:
    data_dir = tmp_path / "tight-root"
    with _fake_ollama_tags_server(["atla/selene-mini:latest"]) as base_url:
        cfg_path = _write_doctor_config(tmp_path, base_url=base_url, data_dir=data_dir)
        report = run_doctor(
            config_path=cfg_path,
            env={"HOME": str(tmp_path)},
            disk_usage_fn=lambda _p: _disk_usage_gib(MIN_DATA_DIR_FREE_GIB - 13.1),
        )

    assert report.ok is False
    by_name = {c.name: c for c in report.checks}
    assert by_name["disk_space"].status == "fail"
    assert "20" in by_name["disk_space"].message
    assert by_name["disk_space"].hint


def test_doctor_fails_when_ollama_is_unreachable(tmp_path: Path) -> None:
    data_dir = tmp_path / "olive-data"
    with _fake_ollama_tags_server([], status_code=503) as base_url:
        cfg_path = _write_doctor_config(tmp_path, base_url=base_url, data_dir=data_dir)
        report = run_doctor(
            config_path=cfg_path,
            env={"HOME": str(tmp_path)},
            disk_usage_fn=lambda _p: _disk_usage_gib(50.0),
        )

    assert report.ok is False
    by_name = {c.name: c for c in report.checks}
    assert by_name["ollama"].status == "fail"
    assert by_name["ollama"].hint


def test_doctor_warns_without_failing_for_missing_optional_cloud_creds_and_unpulled_model(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "olive-data"
    with _fake_ollama_tags_server(["qwen3.5:4b"]) as base_url:
        cfg_path = _write_doctor_config(
            tmp_path,
            base_url=base_url,
            data_dir=data_dir,
            model="atla/selene-mini",
            provider="gcp",
        )
        report = run_doctor(
            config_path=cfg_path,
            env={"HOME": str(tmp_path)},
            disk_usage_fn=lambda _p: _disk_usage_gib(50.0),
        )

    assert report.ok is True
    by_name = {c.name: c for c in report.checks}
    assert by_name["ollama"].status == "pass"
    assert by_name["configured_model"].status == "warn"
    assert "ollama pull atla/selene-mini" in by_name["configured_model"].hint
    assert by_name["cloud_credentials"].status == "warn"
    assert "GOOGLE_APPLICATION_CREDENTIALS" in by_name["cloud_credentials"].hint


def test_doctor_fails_cleanly_on_invalid_toml_config(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "broken.toml"
    bad_cfg.write_text("[inference\nbad toml ====", encoding="utf-8")

    stdout = io.StringIO()
    stderr = io.StringIO()
    rc = cli_main(
        ["--config", str(bad_cfg), "doctor"],
        stdout=stdout,
        stderr=stderr,
    )
    assert rc == 1
    assert "[FAIL] config" in stdout.getvalue()


def test_doctor_cli_json_output_and_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "olive-data"
    with _fake_ollama_tags_server(["atla/selene-mini:latest"]) as base_url:
        cfg_path = _write_doctor_config(
            tmp_path,
            base_url=base_url,
            data_dir=data_dir,
            provider="local",
        )
        monkeypatch.setattr(shutil, "disk_usage", lambda _p: _disk_usage_gib(40.0))

        stdout = io.StringIO()
        stderr = io.StringIO()
        rc = cli_main(
            ["--config", str(cfg_path), "doctor", "--json"],
            stdout=stdout,
            stderr=stderr,
        )

    assert rc == 0, stderr.getvalue()
    payload = json.loads(stdout.getvalue())
    assert payload["ok"] is True
    names = {c["name"] for c in payload["checks"]}
    assert {"config", "ollama", "disk_space", "cloud_credentials"}.issubset(names)
