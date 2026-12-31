from __future__ import annotations

from pathlib import Path

import pytest

from olive_oil.config import OliveOilConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_example_toml_loads_cleanly() -> None:
    cfg = load_config(REPO_ROOT / "olive-oil.example.toml", env={})

    assert cfg.storage.data_dir == "/path/to/olive-oil-data"
    assert cfg.inference.backend == "ollama"
    assert cfg.inference.base_url == "http://127.0.0.1:11434"
    assert cfg.inference.model == "atla/selene-mini"
    assert cfg.inference.temperature == 0.0
    assert cfg.inference.num_ctx == 4096
    assert cfg.normalizer.max_input_tokens == 2500
    assert cfg.normalizer.hard_token_ceiling == 3072
    assert cfg.normalizer.section_budgets.diff == 850
    assert cfg.verifier.min_quote_chars == 8
    assert cfg.verifier.fail_open_on_unusable is True
    assert cfg.signals.credential_paths.exclude_paths == [
        "tests/fixtures/**",
        "docs/examples/**",
    ]
    assert cfg.training.hf_private is True
    assert cfg.early_exit.enabled is False
    assert cfg.early_exit.max_hold_probability == 0.02
    assert cfg.early_exit.model_path == ""
    assert "EllianCarlos/pizza-delivery" in cfg.repos


def test_load_config_uses_defaults_when_no_file_exists(tmp_path: Path) -> None:
    cfg = load_config(
        env={"XDG_CONFIG_HOME": str(tmp_path / "missing-xdg")},
    )

    assert isinstance(cfg, OliveOilConfig)
    assert cfg.inference.backend == "ollama"
    assert cfg.server.host == "127.0.0.1"
    assert cfg.server.port == 8787
    assert cfg.early_exit.enabled is False
    assert cfg.early_exit.max_hold_probability == 0.02
    assert cfg.early_exit.model_path == ""


def test_load_config_precedence_cli_over_env_over_default(tmp_path: Path) -> None:
    xdg = tmp_path / "xdg"
    default_file = xdg / "olive-oil" / "olive-oil.toml"
    default_file.parent.mkdir(parents=True)
    default_file.write_text('[inference]\nmodel = "from-default"\n', encoding="utf-8")

    env_file = tmp_path / "env.toml"
    env_file.write_text('[inference]\nmodel = "from-env-file"\n', encoding="utf-8")

    cli_file = tmp_path / "cli.toml"
    cli_file.write_text('[inference]\nmodel = "from-cli"\n', encoding="utf-8")

    cfg_default = load_config(env={"XDG_CONFIG_HOME": str(xdg)})
    assert cfg_default.inference.model == "from-default"

    cfg_env = load_config(
        env={"XDG_CONFIG_HOME": str(xdg), "OLIVE_OIL_CONFIG": str(env_file)},
    )
    assert cfg_env.inference.model == "from-env-file"

    cfg_cli = load_config(
        cli_file,
        env={"XDG_CONFIG_HOME": str(xdg), "OLIVE_OIL_CONFIG": str(env_file)},
    )
    assert cfg_cli.inference.model == "from-cli"


def test_load_config_raises_when_explicit_or_env_file_missing(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.toml"

    with pytest.raises(FileNotFoundError):
        load_config(missing, env={})

    with pytest.raises(FileNotFoundError):
        load_config(env={"OLIVE_OIL_CONFIG": str(missing)})


def test_env_var_overrides_toml_values(tmp_path: Path) -> None:
    cfg_file = tmp_path / "olive-oil.toml"
    cfg_file.write_text(
        '[inference]\nbackend = "ollama"\nmodel = "qwen3.5:4b"\n[server]\nport = 8787\n',
        encoding="utf-8",
    )

    cfg = load_config(
        cfg_file,
        env={
            "OLIVE_OIL_DATA_DIR": "/mnt/outros/olive-oil",
            "OLIVE_OIL_INFERENCE_BACKEND": "openai-compatible",
            "OLIVE_OIL_INFERENCE_BASE_URL": "http://127.0.0.1:9999",
            "OLIVE_OIL_INFERENCE_MODEL": "custom/judge",
            "OLIVE_OIL_SERVER_PORT": "9001",
            "OLIVE_OIL_FAIL_OPEN": "false",
            "OLIVE_OIL__VERIFIER__MIN_QUOTE_CHARS": "12",
            "OLIVE_OIL__NORMALIZER__MAX_INPUT_TOKENS": "1800",
        },
    )

    assert cfg.storage.data_dir == "/mnt/outros/olive-oil"
    assert cfg.inference.backend == "openai-compatible"
    assert cfg.inference.base_url == "http://127.0.0.1:9999"
    assert cfg.inference.model == "custom/judge"
    assert cfg.server.port == 9001
    assert cfg.verifier.fail_open_on_unusable is False
    assert cfg.verifier.min_quote_chars == 12
    assert cfg.normalizer.max_input_tokens == 1800


def test_for_repo_resolves_nested_overrides_without_mutating_base(tmp_path: Path) -> None:
    cfg_file = tmp_path / "olive-oil.toml"
    cfg_file.write_text(
        """
[inference]
model = "atla/selene-mini"

[verifier]
fail_open_on_unusable = true

[normalizer.section_budgets]
request = 400
diff = 850

[signals.credential_paths]
exclude_paths = ["tests/fixtures/**"]

[repos."owner/strict-repo".verifier]
fail_open_on_unusable = false

[repos."owner/strict-repo".normalizer.section_budgets]
diff = 1200

[repos."owner/strict-repo".signals.credential_paths]
exclude_paths = ["custom/sandbox.rs"]
""",
        encoding="utf-8",
    )

    base = load_config(cfg_file, env={})
    resolved = base.for_repo("owner/strict-repo")

    assert resolved.verifier.fail_open_on_unusable is False
    assert resolved.normalizer.section_budgets.diff == 1200
    assert resolved.normalizer.section_budgets.request == 400
    assert resolved.signals.credential_paths.exclude_paths == ["custom/sandbox.rs"]
    assert resolved.inference.model == "atla/selene-mini"

    # Base config remains untouched.
    assert base.verifier.fail_open_on_unusable is True
    assert base.normalizer.section_budgets.diff == 850
    assert base.signals.credential_paths.exclude_paths == ["tests/fixtures/**"]

    # Unknown repo falls back to base values cleanly.
    other = base.for_repo("owner/other-repo")
    assert other.verifier.fail_open_on_unusable is True
    assert other.normalizer.section_budgets.diff == 850


def test_early_exit_config_toml_env_and_per_repo_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "olive-oil.toml"
    cfg_file.write_text(
        """
[early_exit]
enabled = false
max_hold_probability = 0.02
model_path = ""

[repos."owner/high-volume".early_exit]
enabled = true
max_hold_probability = 0.015
model_path = "/models/router.json"
""",
        encoding="utf-8",
    )

    base = load_config(cfg_file, env={})
    assert base.early_exit.enabled is False
    assert base.early_exit.max_hold_probability == 0.02
    assert base.early_exit.model_path == ""

    repo_cfg = base.for_repo("owner/high-volume")
    assert repo_cfg.early_exit.enabled is True
    assert repo_cfg.early_exit.max_hold_probability == 0.015
    assert repo_cfg.early_exit.model_path == "/models/router.json"
    # Base remains strictly disabled.
    assert base.early_exit.enabled is False

    env_cfg = load_config(
        cfg_file,
        env={
            "OLIVE_OIL__EARLY_EXIT__ENABLED": "true",
            "OLIVE_OIL__EARLY_EXIT__MAX_HOLD_PROBABILITY": "0.01",
            "OLIVE_OIL__EARLY_EXIT__MODEL_PATH": "/tmp/custom-router.json",
        },
    )
    assert env_cfg.early_exit.enabled is True
    assert env_cfg.early_exit.max_hold_probability == 0.01
    assert env_cfg.early_exit.model_path == "/tmp/custom-router.json"
