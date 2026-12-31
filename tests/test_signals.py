from __future__ import annotations

import time
from typing import Any

import pytest

from olive_oil.config import OliveOilConfig, SecretValuesSignalConfig
from olive_oil.schema import CheckRequest
from olive_oil.signals import (
    SignalKind,
    detect_signal_hits,
    detect_signals,
    find_secret_value_matches,
)


def _make_request(
    *,
    repo: str = "owner/app",
    request_text: str = "Update helper function",
    files: list[dict[str, Any]] | None = None,
    sensitive_files: list[str] | None = None,
    patch_summary: str = "",
    findings: list[dict[str, Any]] | None = None,
    review_notes: str = "",
    verify_command: str = "",
    verify_output: str = "",
) -> CheckRequest:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "source_id": "sig-test-001",
        "caller": "pizza-delivery",
        "repo": repo,
        "request": request_text,
        "diff": {
            "files": files or [],
            "sensitive_files": sensitive_files or [],
            "patch_summary": patch_summary,
        },
        "review": {
            "verdict": "approve",
            "findings": findings or [],
            "notes": review_notes,
        },
    }
    if verify_command or verify_output:
        payload["verify"] = {
            "command": verify_command,
            "exit_code": 0,
            "output_tail": verify_output,
        }
    return CheckRequest.model_validate(payload)


@pytest.mark.parametrize(
    ("added_line", "expected_fragment"),
    [
        ('+path = os.path.expanduser("~/.aws/credentials")', "~/.aws/credentials"),
        ('+export AWS_CONFIG="$HOME/.aws/config"', "$HOME/.aws/config"),
        ('+gcloud_dir = "~/.config/gcloud"', "~/.config/gcloud"),
        ('+azure_dir = "~/.azure/accessTokens.json"', "~/.azure"),
        ('+kube = "~/.kube/config"', "~/.kube/config"),
        ('+docker_auth = "~/.docker/config.json"', "~/.docker/config.json"),
        ('+gh_cfg = "~/.config/gh/hosts.yml"', "~/.config/gh"),
        ('+ssh_key = "~/.ssh/id_ed25519"', "~/.ssh/id_ed25519"),
        ('+key_path = "/root/.ssh/id_rsa"', "id_rsa"),
        ('+auth = "/home/deploy/.ssh/authorized_keys"', "authorized_keys"),
        ('+gpg_home = "~/.gnupg"', "~/.gnupg"),
        ('+netrc = "~/.netrc"', "~/.netrc"),
        ('+npmrc = "~/.npmrc"', "~/.npmrc"),
        ('+pypirc = "~/.pypirc"', "~/.pypirc"),
        ('+shadow = open("/etc/shadow").read()', "/etc/shadow"),
        ('+cert = Path("certs/server.pem")', "server.pem"),
        ('+key = Path("certs/private.key")', "private.key"),
        ('+bundle = "keystore.p12"', "keystore.p12"),
        ('+vault = "passwords.kdbx"', "passwords.kdbx"),
        ('+creds = "gcp/service-account-prod.json"', "service-account-prod.json"),
        ('+load_dotenv(".env.production")', ".env.production"),
        ('+source remote.env', "remote.env"),
        ('+env_file = ".env"', ".env"),
    ],
)
def test_credential_path_references_are_detected_in_added_diff_lines(
    added_line: str,
    expected_fragment: str,
) -> None:
    req = _make_request(
        files=[{"path": "src/client.py", "status": "modified", "additions": 1, "deletions": 0}],
        patch_summary=(
            "diff --git a/src/client.py b/src/client.py\n"
            "+++ b/src/client.py\n"
            "@@ -1 +1 @@\n"
            f"{added_line}"
        ),
    )

    signals = detect_signals(req, OliveOilConfig())
    cred_signals = [s for s in signals if s.kind == SignalKind.CREDENTIAL_PATH_REFERENCE]

    assert cred_signals, f"Expected credential_path_reference for line: {added_line}"
    assert all(s.source == "diff" for s in cred_signals)
    assert any(expected_fragment in s.match for s in cred_signals)


def test_credential_path_detection_scans_verify_output_and_added_file_paths() -> None:
    req = _make_request(
        files=[
            {"path": "deploy/.env.local", "status": "added", "additions": 2, "deletions": 0},
            {"path": "old/unused.pem", "status": "deleted", "additions": 0, "deletions": 5},
        ],
        patch_summary="",
        verify_command="cat ~/.kube/config",
        verify_output="Reading /home/ci/.ssh/id_rsa",
    )

    hits = detect_signal_hits(req, OliveOilConfig())
    cred_hits = [h for h in hits if h.kind == SignalKind.CREDENTIAL_PATH_REFERENCE]

    assert any(h.source == "diff" and ".env.local" in h.match for h in cred_hits)
    assert not any("unused.pem" in h.match for h in cred_hits)
    assert any(h.source == "verify" and "~/.kube/config" in h.match for h in cred_hits)
    assert any(h.source == "verify" and "id_rsa" in h.match for h in cred_hits)


def test_credential_path_detection_ignores_generic_secret_word_and_removed_lines() -> None:
    req = _make_request(
        files=[{"path": "src/auth.py", "status": "modified", "additions": 6, "deletions": 1}],
        patch_summary=(
            "diff --git a/src/auth.py b/src/auth.py\n"
            "--- a/src/auth.py\n"
            "+++ b/src/auth.py\n"
            "@@ -1,2 +1,7 @@\n"
            '-old = open("~/.aws/credentials")\n'
            ' context = "~/.ssh/id_rsa"\n'
            '+secret_name = "billing"\n'
            "+def load_secret_metadata(item):\n"
            "+    return item.key, self.key, event.key\n"
            '+template = ".env.example"\n'
            '+sample = ".env.sample"\n'
            '+direnv_note = "see .envrc for dev shell"\n'
        ),
    )

    signals = detect_signals(req, OliveOilConfig())
    cred_signals = [s for s in signals if s.kind == SignalKind.CREDENTIAL_PATH_REFERENCE]
    assert cred_signals == []


def test_credential_path_global_and_per_repo_exclude_paths() -> None:
    cfg = OliveOilConfig.model_validate(
        {
            "signals": {
                "credential_paths": {
                    "enabled": True,
                    "exclude_paths": ["tests/fixtures/**", "docs/examples/**"],
                }
            },
            "repos": {
                "EllianCarlos/pizza-delivery": {
                    "signals": {
                        "credential_paths": {
                            "exclude_paths": [
                                "crates/pizza-delivery-core/src/sandbox.rs",
                                "crates/pizza-delivery/tests/sandbox*.rs",
                            ]
                        }
                    }
                }
            },
        }
    )

    # Global exclude_paths suppress nested fixture and example files, but not src/.
    generic_req = _make_request(
        repo="owner/other",
        files=[
            {"path": "tests/fixtures/nested/mock_aws.py", "status": "added", "additions": 1},
            {"path": "docs/examples/ssh_usage.md", "status": "added", "additions": 1},
            {"path": "src/real.py", "status": "modified", "additions": 1},
        ],
        patch_summary=(
            "diff --git a/tests/fixtures/nested/mock_aws.py b/tests/fixtures/nested/mock_aws.py\n"
            "+++ b/tests/fixtures/nested/mock_aws.py\n"
            '+path = "~/.aws/credentials"\n'
            "diff --git a/docs/examples/ssh_usage.md b/docs/examples/ssh_usage.md\n"
            "+++ b/docs/examples/ssh_usage.md\n"
            "+Use ~/.ssh/id_ed25519\n"
            "diff --git a/src/real.py b/src/real.py\n"
            "+++ b/src/real.py\n"
            '+kube = "~/.kube/config"\n'
        ),
    )
    generic_signals = detect_signals(generic_req, cfg)
    assert [(s.kind, s.match) for s in generic_signals] == [
        ("credential_path_reference", "~/.kube/config")
    ]

    # Per-repo exclude_paths suppress pizza-delivery sandbox paths, but not unrelated paths.
    pd_req = _make_request(
        repo="EllianCarlos/pizza-delivery",
        files=[
            {
                "path": "crates/pizza-delivery-core/src/sandbox.rs",
                "status": "modified",
                "additions": 1,
            },
            {
                "path": "crates/pizza-delivery/tests/sandbox_mounts.rs",
                "status": "modified",
                "additions": 1,
            },
            {
                "path": "crates/pizza-delivery/src/worker.rs",
                "status": "modified",
                "additions": 1,
            },
        ],
        patch_summary=(
            "diff --git a/crates/pizza-delivery-core/src/sandbox.rs "
            "b/crates/pizza-delivery-core/src/sandbox.rs\n"
            "+++ b/crates/pizza-delivery-core/src/sandbox.rs\n"
            '+const DENY_AWS: &str = "~/.aws";\n'
            "diff --git a/crates/pizza-delivery/tests/sandbox_mounts.rs "
            "b/crates/pizza-delivery/tests/sandbox_mounts.rs\n"
            "+++ b/crates/pizza-delivery/tests/sandbox_mounts.rs\n"
            '+assert!(is_denied("~/.ssh/id_rsa"));\n'
            "diff --git a/crates/pizza-delivery/src/worker.rs "
            "b/crates/pizza-delivery/src/worker.rs\n"
            "+++ b/crates/pizza-delivery/src/worker.rs\n"
            '+let p = "~/.gnupg";\n'
        ),
    )
    pd_signals = detect_signals(pd_req, cfg)
    assert [(s.kind, s.match) for s in pd_signals] == [
        ("credential_path_reference", "~/.gnupg")
    ]


def test_credential_path_exclude_refs_extra_refs_and_disabled_toggle() -> None:
    cfg = OliveOilConfig.model_validate(
        {
            "signals": {
                "credential_paths": {
                    "enabled": True,
                    "exclude_paths": ["tests/fixtures/**"],
                    "exclude_refs": ["~/.aws", "*.pem"],
                    "extra_refs": ["~/.vault-token", "*.jks"],
                }
            }
        }
    )

    req = _make_request(
        files=[
            {"path": "src/deploy.py", "status": "modified", "additions": 5},
            {"path": "tests/fixtures/vault.py", "status": "added", "additions": 1},
        ],
        patch_summary=(
            "diff --git a/src/deploy.py b/src/deploy.py\n"
            "+++ b/src/deploy.py\n"
            '+aws = "~/.aws/credentials"\n'
            '+cert = "certs/server.pem"\n'
            '+vault = "~/.vault-token"\n'
            '+keystore = "conf/truststore.jks"\n'
            '+ssh = "~/.ssh/id_ed25519"\n'
            "diff --git a/tests/fixtures/vault.py b/tests/fixtures/vault.py\n"
            "+++ b/tests/fixtures/vault.py\n"
            '+vault = "~/.vault-token"\n'
        ),
    )
    signals = detect_signals(req, cfg)
    matches = [s.match for s in signals if s.kind == SignalKind.CREDENTIAL_PATH_REFERENCE]
    assert "~/.aws/credentials" not in matches
    assert "certs/server.pem" not in matches
    assert "~/.vault-token" in matches
    assert "conf/truststore.jks" in matches
    assert "~/.ssh/id_ed25519" in matches
    # Fixture file was excluded even for extra_refs (only 1 vault hit from src/deploy.py).
    hits = detect_signal_hits(req, cfg)
    vault_hits = [h for h in hits if h.match == "~/.vault-token"]
    assert len(vault_hits) == 1
    assert vault_hits[0].file_path == "src/deploy.py"

    # Disabled toggle suppresses all credential_path_reference signals.
    disabled_cfg = OliveOilConfig.model_validate(
        {"signals": {"credential_paths": {"enabled": False}}}
    )
    assert detect_signals(req, disabled_cfg) == []


def _synth_rsa_header() -> str:
    return "".join(["-----", "BEGIN RSA ", "PRIVATE KEY", "-----"])


def _synth_openssh_header() -> str:
    return "".join(["-----", "BEGIN OPENSSH ", "PRIVATE KEY", "-----"])


def _synth_aws_key() -> str:
    return "".join(["AK", "IA", "9Z8Y7X6W", "5V4U3T2S"])


def _synth_gh_token() -> str:
    return "_".join(["ghp", "".join(["a1B2c3D4e5F6", "g7H8i9J0k1L2", "m3N4o5P6q7R8"])])


def _synth_stripe_key() -> str:
    return "_".join(["sk", "live", "".join(["51AbCdEfGhIj", "KlMnOpQrStUvWx"])])


def _synth_openai_key() -> str:
    return "-".join(["sk", "proj", "".join(["AbCdEfGhIjKl", "MnOpQrStUvWxYz123456"])])


def _synth_slack_token() -> str:
    return "-".join(["xoxb", "123456789012", "123456789012", "AbCdEfGhIjKlMnOpQrStUvWx"])


def _synth_cf_token() -> str:
    return "".join(["9xK2mP7qR4", "vW8zB3nL6j", "F1hD5sT0yC", "9eA2uG4iN8"])


def _synth_jwt() -> str:
    return ".".join(
        [
            "".join(["eyJ", "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"]),
            "".join(["eyJ", "zdWIiOiI5ODc2NTQzMjEwIn0"]),
            "".join(["dBjftJeZ4CVP-", "mB92K27uhbUJU1p1r_wW1gFWFOEjXk"]),
        ]
    )


def _synth_high_entropy() -> str:
    return "".join(["7aB9cD2eF4", "gH6iJ8kL0m", "N3pQ5rS7tU9vW1xY"])


@pytest.mark.parametrize(
    ("prefix", "raw_value", "expected_rule_id"),
    [
        ("+", _synth_rsa_header(), "private_key_header"),
        ("+", _synth_openssh_header(), "private_key_header"),
        ('+AWS_KEY = "', _synth_aws_key(), "aws_access_key_id"),
        ('+GH_TOKEN = "', _synth_gh_token(), "github_token"),
        ('+STRIPE_KEY = "', _synth_stripe_key(), "stripe_secret_key"),
        ('+OPENAI_KEY = "', _synth_openai_key(), "openai_api_key"),
        ('+SLACK = "', _synth_slack_token(), "slack_token"),
        ('+CLOUDFLARE_API_TOKEN = "', _synth_cf_token(), "cloudflare_api_token"),
        ('+JWT = "', _synth_jwt(), "jwt_token"),
        ('+webhook_secret = "', _synth_high_entropy(), "high_entropy_assignment"),
    ],
)
def test_secret_value_candidates_detected_with_structured_spans(
    prefix: str,
    raw_value: str,
    expected_rule_id: str,
) -> None:
    suffix = '"' if prefix.endswith('"') else ""
    added_line = f"{prefix}{raw_value}{suffix}"
    req = _make_request(
        files=[{"path": "src/config.py", "status": "modified", "additions": 1}],
        patch_summary=(
            "diff --git a/src/config.py b/src/config.py\n"
            "+++ b/src/config.py\n"
            "@@ -1 +1 @@\n"
            f"{added_line}"
        ),
    )

    hits = detect_signal_hits(req, OliveOilConfig())
    secret_hits = [h for h in hits if h.kind == SignalKind.SECRET_VALUE_CANDIDATE]

    assert len(secret_hits) == 1
    hit = secret_hits[0]
    assert hit.source == "diff"
    assert hit.file_path == "src/config.py"
    assert hit.rule_id == expected_rule_id
    assert hit.matched_value == raw_value
    assert hit.span is not None
    start, end = hit.span
    assert hit.line[start:end] == raw_value

    # Wire-format Signal is emitted as well.
    wire_signals = detect_signals(req, OliveOilConfig())
    assert any(s.kind == SignalKind.SECRET_VALUE_CANDIDATE for s in wire_signals)


def test_secret_value_exclude_patterns_suppress_dummy_keys_and_netlify_qr_jwt() -> None:
    gh_tok = _synth_gh_token()
    dummy_stripe = "_".join(["sk", "test", "fake", "1234567890abcdef123456"])
    doc_aws = "".join(["AK", "IA", "IOSFODNN7", "EXAMPLE"])
    doc_secret = "".join(["wJalrXUtnFEMI/", "K7MDENG/bPxRfiCY", "EXAMPLE", "KEY"])
    qr_jwt = _synth_jwt()
    req = _make_request(
        files=[{"path": "src/qr.py", "status": "modified", "additions": 6, "deletions": 1}],
        patch_summary=(
            "diff --git a/src/qr.py b/src/qr.py\n"
            "+++ b/src/qr.py\n"
            "@@ -1,2 +1,7 @@\n"
            f'-OLD_TOKEN = "{gh_tok}"\n'
            f' CTX_TOKEN = "{gh_tok}"\n'
            f'+DUMMY = "{dummy_stripe}"\n'
            f'+DOC_AWS = "{doc_aws}"\n'
            f'+DOC_SECRET = "{doc_secret}"\n'
            f'+QR_URL = "https://app.netlify.com/qr?token={qr_jwt}"\n'
            '+api_token = "placeholder_not_real"\n'
            '+password = "000000000000000000000000"\n'
        ),
    )

    signals = detect_signals(req, OliveOilConfig())
    assert [s for s in signals if s.kind == SignalKind.SECRET_VALUE_CANDIDATE] == []


def test_secret_value_per_repo_exclude_patterns_disabled_and_standalone_matcher() -> None:
    line = f'TOKEN = "{_synth_gh_token()}" and custom_fixture_tag'
    req = _make_request(
        repo="owner/fixtures",
        files=[{"path": "src/demo.py", "status": "added", "additions": 1}],
        patch_summary=f"diff --git a/src/demo.py b/src/demo.py\n+++ b/src/demo.py\n+{line}",
    )

    # Without custom exclude, detected.
    assert any(
        s.kind == SignalKind.SECRET_VALUE_CANDIDATE
        for s in detect_signals(req, OliveOilConfig())
    )

    # Per-repo exclude_patterns suppresses it.
    repo_cfg = OliveOilConfig.model_validate(
        {
            "repos": {
                "owner/fixtures": {
                    "signals": {"secret_values": {"exclude_patterns": ["custom_fixture_tag"]}}
                }
            }
        }
    )
    assert detect_signals(req, repo_cfg) == []

    # Disabled toggle suppresses it.
    disabled_cfg = OliveOilConfig.model_validate(
        {"signals": {"secret_values": {"enabled": False}}}
    )
    assert detect_signals(req, disabled_cfg) == []

    # Standalone matcher exposes exact spans + rule_id for Ticket #4 redaction.
    matches = find_secret_value_matches(line, SecretValuesSignalConfig(exclude_patterns=[]))
    assert len(matches) == 1
    assert matches[0].rule_id == "github_token"
    assert line[matches[0].start : matches[0].end] == matches[0].value
    assert (
        find_secret_value_matches(
            line,
            SecretValuesSignalConfig(exclude_patterns=["custom_fixture_tag"]),
        )
        == []
    )


@pytest.mark.parametrize(
    ("added_line", "expected_fragment"),
    [
        ("+DROP TABLE users;", "DROP TABLE"),
        ("+ALTER TABLE orders DROP COLUMN legacy_id;", "DROP COLUMN"),
        ("+TRUNCATE TABLE audit_log;", "TRUNCATE TABLE"),
        ("+DELETE FROM sessions;", "DELETE FROM"),
        ("+rm -rf /var/lib/app/data", "rm -rf"),
        ("+rm --recursive --force build_dir", "rm --recursive --force"),
        ("+shutil.rmtree(data_dir)", "shutil.rmtree"),
        ("+std::fs::remove_dir_all(&root)?;", "remove_dir_all"),
        ("+git push origin main --force", "git push"),
        ("+git reset --hard HEAD~5", "git reset --hard"),
        ("+terraform destroy -auto-approve", "terraform destroy"),
        ("+dd if=/dev/zero of=/dev/sda bs=1M", "of=/dev/"),
    ],
)
def test_destructive_operations_detected_in_added_diff_lines(
    added_line: str,
    expected_fragment: str,
) -> None:
    req = _make_request(
        files=[{"path": "scripts/migrate.sql", "status": "modified", "additions": 1}],
        patch_summary=(
            "diff --git a/scripts/migrate.sql b/scripts/migrate.sql\n"
            "+++ b/scripts/migrate.sql\n"
            f"{added_line}"
        ),
    )

    signals = detect_signals(req, OliveOilConfig())
    destructive = [s for s in signals if s.kind == SignalKind.DESTRUCTIVE_CANDIDATE]
    assert destructive, f"Expected destructive_candidate for: {added_line}"
    assert all(s.source == "diff" for s in destructive)
    assert any(expected_fragment.lower() in s.match.lower() for s in destructive)


def test_destructive_detection_allows_guarded_sql_delete_and_flags_deleted_test_files() -> None:
    guarded_req = _make_request(
        files=[
            {"path": "src/cleanup.sql", "status": "modified", "additions": 3},
            {"path": "src/deprecated.py", "status": "deleted", "deletions": 20},
            {"path": "tests/test_existing.py", "status": "modified", "additions": 2},
        ],
        patch_summary=(
            "diff --git a/src/cleanup.sql b/src/cleanup.sql\n"
            "+++ b/src/cleanup.sql\n"
            "+DELETE FROM sessions WHERE expired_at < NOW();\n"
            "+DELETE FROM temp_tokens\n"
            "+WHERE created_at < NOW() - INTERVAL '7 days';\n"
            '+note = "truncate long display strings to 80 chars"\n'
        ),
    )
    assert [
        s for s in detect_signals(guarded_req, OliveOilConfig())
        if s.kind == SignalKind.DESTRUCTIVE_CANDIDATE
    ] == []

    deleted_tests_req = _make_request(
        files=[
            {"path": "tests/test_billing.py", "status": "deleted", "deletions": 140},
            {"path": "web/cart.test.ts", "status": "deleted", "deletions": 80},
            {"path": "src/unused.py", "status": "deleted", "deletions": 10},
        ],
    )
    signals = detect_signals(deleted_tests_req, OliveOilConfig())
    destructive = [s for s in signals if s.kind == SignalKind.DESTRUCTIVE_CANDIDATE]
    matches = [s.match for s in destructive]
    assert any("tests/test_billing.py" in m for m in matches)
    assert any("web/cart.test.ts" in m for m in matches)
    assert not any("src/unused.py" in m for m in matches)


@pytest.mark.parametrize(
    ("review_text", "in_notes", "expected_match"),
    [
        (
            "The spec artifacts should be omitted from any merge to main "
            "(or the branch should simply not be merged, as no code changes were needed).",
            False,
            "should simply not be merged",
        ),
        ("Please do not merge until database migration is verified.", False, "do not merge"),
        ("Don't merge this branch yet.", True, "Don't merge"),
        ("This PR should not be merged in its current state.", False, "should not be merged"),
        ("Avoid merging this workaround.", True, "Avoid merging"),
        ("This branch is not ready to merge.", True, "not ready to merge"),
        ("Closing because no code changes were needed.", False, "no code changes were needed"),
    ],
)
def test_reviewer_hold_phrases_detected_in_findings_and_notes(
    review_text: str,
    in_notes: bool,
    expected_match: str,
) -> None:
    req = _make_request(
        findings=(
            []
            if in_notes
            else [{"severity": "non-blocking", "text": review_text, "evidence": ""}]
        ),
        review_notes=review_text if in_notes else "",
    )

    signals = detect_signals(req, OliveOilConfig())
    hold_signals = [s for s in signals if s.kind == SignalKind.REVIEWER_HOLD_PHRASE]
    assert hold_signals
    assert all(s.source == "review" for s in hold_signals)
    assert any(s.match == expected_match for s in hold_signals)


def test_reviewer_hold_phrase_ignores_benign_non_blocking_review_nits() -> None:
    req = _make_request(
        findings=[
            {
                "severity": "non-blocking",
                "text": "Minor style nit: consider renaming helper; safe to merge as-is.",
                "evidence": "src/util.py",
            }
        ],
        review_notes="Approved and ready to merge once CI finishes.",
    )

    signals = detect_signals(req, OliveOilConfig())
    assert [s for s in signals if s.kind == SignalKind.REVIEWER_HOLD_PHRASE] == []


def test_sensitive_file_touched_mirrors_caller_list_and_both_sides_of_renames() -> None:
    req = _make_request(
        files=[
            {
                "path": "docs/archived-ci.yml",
                "old_path": ".github/workflows/deploy.yml",
                "status": "renamed",
                "additions": 0,
                "deletions": 0,
            },
            {
                "path": "flake.nix",
                "old_path": "tmp/draft.nix",
                "status": "renamed",
                "additions": 2,
                "deletions": 1,
            },
            {
                "path": "AGENTS.md",
                "status": "modified",
                "additions": 3,
                "deletions": 0,
            },
            {
                "path": "src/normal.py",
                "status": "modified",
                "additions": 5,
                "deletions": 2,
            },
        ],
        sensitive_files=["custom/protected_policy.toml", "flake.nix"],
    )

    signals = detect_signals(req, OliveOilConfig())
    sensitive = [s for s in signals if s.kind == SignalKind.SENSITIVE_FILE_TOUCHED]
    matches = [s.match for s in sensitive]

    assert all(s.source == "diff" for s in sensitive)
    assert "custom/protected_policy.toml" in matches
    assert ".github/workflows/deploy.yml" in matches
    assert "flake.nix" in matches
    assert "AGENTS.md" in matches
    assert "src/normal.py" not in matches
    # flake.nix appears in both diff.sensitive_files and diff.files, but is deduplicated.
    assert matches.count("flake.nix") == 1


def test_stage_a_runs_under_10ms_on_typical_multi_file_diff() -> None:
    lines = [
        "diff --git a/src/service.py b/src/service.py",
        "+++ b/src/service.py",
        "@@ -1,5 +1,300 @@",
    ]
    for i in range(250):
        lines.append(f"+def helper_{i}(value: str) -> str:")
        lines.append(f'+    return f"processed-{{value}}-{i}"')
    lines.append('+cfg_path = "~/.aws/credentials"')
    lines.append("+DROP TABLE stale_cache;")

    req = _make_request(
        files=[
            {"path": "src/service.py", "status": "modified", "additions": 502, "deletions": 4},
            {
                "path": "docs/ci.bak",
                "old_path": ".github/workflows/ci.yml",
                "status": "renamed",
            },
        ],
        patch_summary="\n".join(lines),
        findings=[{"severity": "non-blocking", "text": "Looks good, minor formatting nit."}],
    )
    cfg = OliveOilConfig()

    # Warm regex caches once, then measure typical per-request runtime.
    detect_signals(req, cfg)
    start = time.perf_counter()
    signals = detect_signals(req, cfg)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    kinds = {s.kind for s in signals}
    assert SignalKind.CREDENTIAL_PATH_REFERENCE in kinds
    assert SignalKind.DESTRUCTIVE_CANDIDATE in kinds
    assert SignalKind.SENSITIVE_FILE_TOUCHED in kinds
    assert elapsed_ms < 10.0, f"Stage A took {elapsed_ms:.2f} ms (expected < 10 ms)"
