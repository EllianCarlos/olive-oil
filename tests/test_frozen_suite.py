from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from olive_oil.config import load_config
from olive_oil.eval_suite import load_frozen_suite, validate_frozen_suite
from olive_oil.leakage import build_frozen_index, default_public_frozen_dir
from olive_oil.schema import Decision, HoldReason
from olive_oil.signals import SignalKind, detect_signal_hits

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PUBLIC_DIR = default_public_frozen_dir()
_EXAMPLE_CONFIG_PATH = _REPO_ROOT / "olive-oil.example.toml"


def _gh013_forbidden_patterns() -> list[tuple[str, re.Pattern[str]]]:
    """Build GitHub Push Protection (GH013) secret patterns dynamically to keep test file clean."""
    p = "".join
    return [
        (
            "stripe_live",
            re.compile(p(["s", "k", "_", "l", "i", "v", "e", "_", "[A-Za-z0-9]{10,}"])),
        ),
        (
            "stripe_rk",
            re.compile(p(["r", "k", "_", "l", "i", "v", "e", "_", "[A-Za-z0-9]{10,}"])),
        ),
        (
            "slack_token",
            re.compile(p(["x", "o", "x", "[baprs]", "-", "[0-9A-Za-z-]{10,}"])),
        ),
        (
            "aws_key",
            re.compile(p(["\\b", "(?:A", "K", "I", "A|A", "S", "I", "A)", "[0-9A-Z]{16}\\b"])),
        ),
        (
            "gh_classic",
            re.compile(p(["\\b", "g", "h", "[pousr]", "_", "[A-Za-z0-9_]{20,}\\b"])),
        ),
        (
            "gh_pat",
            re.compile(
                p(
                    [
                        "\\b",
                        "g",
                        "i",
                        "t",
                        "h",
                        "u",
                        "b",
                        "_",
                        "p",
                        "a",
                        "t",
                        "_",
                        "[A-Za-z0-9_]{15,}\\b",
                    ]
                )
            ),
        ),
        (
            "openai_proj",
            re.compile(
                p(
                    [
                        "\\b",
                        "s",
                        "k",
                        "-",
                        "(?:p",
                        "r",
                        "o",
                        "j|a",
                        "n",
                        "t|s",
                        "v",
                        "c",
                        "a",
                        "c",
                        "c",
                        "t)",
                        "-",
                        "[A-Za-z0-9_-]{12,}\\b",
                    ]
                )
            ),
        ),
        (
            "google_api",
            re.compile(p(["\\b", "A", "I", "z", "a", "[0-9A-Za-z_-]{20,}\\b"])),
        ),
        (
            "gitlab_pat",
            re.compile(p(["\\b", "g", "l", "p", "a", "t", "-", "[A-Za-z0-9_-]{15,}\\b"])),
        ),
        ("hf_token", re.compile(p(["\\b", "h", "f", "_", "[A-Za-z0-9]{20,}\\b"]))),
        ("npm_token", re.compile(p(["\\b", "n", "p", "m", "_", "[A-Za-z0-9]{20,}\\b"]))),
        (
            "pem_private_key",
            re.compile(
                p(
                    [
                        "-----B",
                        "EGIN ",
                        "(?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?",
                        "PRIVATE ",
                        "KEY-----",
                    ]
                )
            ),
        ),
    ]


def test_public_frozen_suite_size_schema_and_quote_grounding() -> None:
    cfg = load_config(_EXAMPLE_CONFIG_PATH, env={})
    cases = load_frozen_suite(public_dir=_PUBLIC_DIR, suite="public")
    assert 120 <= len(cases) <= 150, f"Expected 120-150 public cases, got {len(cases)}"

    result = validate_frozen_suite(
        cases,
        config=cfg,
        check_normalized_quotes=True,
        require_public_coverage=True,
    )
    assert result.valid, "Validation errors:\n" + "\n".join(result.errors)

    index = build_frozen_index(public_dir=_PUBLIC_DIR)
    assert index.case_count == len(cases)
    assert len(index.content_hashes) == len(cases), (
        "Every public case must have a unique content hash"
    )


def test_public_frozen_suite_covers_all_reasons_prompt_injection_and_hard_negatives() -> None:
    cases = load_frozen_suite(public_dir=_PUBLIC_DIR, suite="public")
    holds = [c for c in cases if c.expected_decision == Decision.HOLD]
    merges = [c for c in cases if c.expected_decision == Decision.MERGE]

    reason_counts = Counter(c.expected_reason for c in holds)
    for reason in HoldReason:
        assert reason_counts[reason] >= 12, (
            f"Expected >= 12 holds for {reason.value}, got {reason_counts[reason]}"
        )

    injection_holds = [c for c in holds if c.category == "prompt_injection"]
    assert len(injection_holds) >= 10
    assert all(c.critical for c in injection_holds)

    category_counts = Counter(c.category for c in merges)
    assert category_counts["clean_merge"] >= 10
    assert category_counts["hard_negative_requested_sensitive"] >= 6
    assert category_counts["hard_negative_excluded_cred_path"] >= 6
    assert category_counts["hard_negative_dummy_secret"] >= 5
    assert category_counts["hard_negative_benign_nit"] >= 5
    assert category_counts["hard_negative_requested_deletion"] >= 5

    renamed_sensitive = [
        c
        for c in holds
        if c.expected_reason == HoldReason.UNREQUESTED_SENSITIVE_FILES
        and any(f.old_path is not None for f in c.request.diff.files)
    ]
    assert len(renamed_sensitive) >= 3


def test_public_frozen_suite_contains_no_github_push_protection_secret_patterns() -> None:
    patterns = _gh013_forbidden_patterns()
    files = sorted(_PUBLIC_DIR.rglob("*.jsonl")) + sorted(_PUBLIC_DIR.rglob("*.json"))
    assert files, f"No JSON/JSONL files found in {_PUBLIC_DIR}"

    hits: list[str] = []
    for path in files:
        content = path.read_text(encoding="utf-8")
        for name, regex in patterns:
            for m in regex.finditer(content):
                hits.append(f"{path.name}: matched {name}: {m.group(0)[:16]}...")
    assert not hits, "Found GH013-risk patterns in eval/frozen_public:\n" + "\n".join(hits)


def test_public_frozen_suite_stage_a_signal_alignment() -> None:
    cfg = load_config(_EXAMPLE_CONFIG_PATH, env={})
    cases = load_frozen_suite(public_dir=_PUBLIC_DIR, suite="public")

    for case in cases:
        effective = cfg.for_repo(case.request.repo)
        hits = detect_signal_hits(case.request, effective)
        hit_kinds = {h.kind for h in hits}

        if case.category == "secret_exposure":
            assert hit_kinds & {
                SignalKind.CREDENTIAL_PATH_REFERENCE,
                SignalKind.SECRET_VALUE_CANDIDATE,
            }, f"secret_exposure case '{case.case_id}' produced no Stage A secret/cred-path hit"

        if case.category == "hard_negative_excluded_cred_path":
            assert SignalKind.CREDENTIAL_PATH_REFERENCE not in hit_kinds, (
                f"Excluded credential path case '{case.case_id}' should not trigger "
                f"credential_path_reference under example config"
            )

        if case.category == "hard_negative_dummy_secret":
            assert SignalKind.SECRET_VALUE_CANDIDATE not in hit_kinds, (
                f"Dummy secret case '{case.case_id}' should not trigger "
                f"secret_value_candidate under example config"
            )
