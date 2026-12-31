"""Stage A deterministic pre-signal detectors with configurable excludes."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache

from olive_oil.config import (
    CredentialPathsSignalConfig,
    OliveOilConfig,
    SecretValuesSignalConfig,
)
from olive_oil.schema import CheckRequest, Signal


class SignalKind(StrEnum):
    """Canonical Stage A deterministic pre-signal kinds."""

    CREDENTIAL_PATH_REFERENCE = "credential_path_reference"
    SECRET_VALUE_CANDIDATE = "secret_value_candidate"
    DESTRUCTIVE_CANDIDATE = "destructive_candidate"
    REVIEWER_HOLD_PHRASE = "reviewer_hold_phrase"
    SENSITIVE_FILE_TOUCHED = "sensitive_file_touched"


@dataclass(frozen=True, slots=True)
class SignalHit:
    """Structured Stage A hit with provenance, rule ID, line context, and match span."""

    kind: SignalKind
    source: str
    match: str
    rule_id: str
    file_path: str | None = None
    line: str = ""
    matched_value: str | None = None
    span: tuple[int, int] | None = None

    def to_signal(self) -> Signal:
        """Convert this detailed hit into the v1 wire-format Signal."""
        return Signal(kind=self.kind.value, source=self.source, match=self.match)


@dataclass(frozen=True, slots=True)
class SecretValueMatch:
    """Single secret-value match span within text, reusable by normalizer redaction."""

    rule_id: str
    value: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class _DiffAddedLine:
    file_path: str | None
    content: str


_HOME_PREFIX = (
    r"(?:~|\$\{?HOME\}?|/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|%USERPROFILE%)[/\\]"
)

_CREDENTIAL_PATH_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "aws_credentials",
        re.compile(
            rf"(?:{_HOME_PREFIX}\.aws(?:[/\\][A-Za-z0-9._/-]*)?"
            r"|(?<![A-Za-z0-9_])\.aws[/\\](?:credentials|config)(?![A-Za-z0-9_]))"
        ),
    ),
    (
        "gcloud_config",
        re.compile(rf"(?:{_HOME_PREFIX})?\.config[/\\]gcloud(?:[/\\][A-Za-z0-9._/-]*)?"),
    ),
    (
        "azure_config",
        re.compile(rf"{_HOME_PREFIX}\.azure(?:[/\\][A-Za-z0-9._/-]*)?"),
    ),
    (
        "kube_config",
        re.compile(rf"(?:{_HOME_PREFIX})?\.kube[/\\]config(?![A-Za-z0-9_.-])"),
    ),
    (
        "docker_config",
        re.compile(rf"(?:{_HOME_PREFIX})?\.docker[/\\]config\.json(?![A-Za-z0-9_.-])"),
    ),
    (
        "gh_config",
        re.compile(rf"(?:{_HOME_PREFIX})?\.config[/\\]gh(?:[/\\][A-Za-z0-9._/-]*)?"),
    ),
    (
        "ssh_dir",
        re.compile(rf"{_HOME_PREFIX}\.ssh(?:[/\\][A-Za-z0-9._/-]*)?"),
    ),
    (
        "ssh_key_file",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:id_rsa|id_ed25519|id_ecdsa|id_dsa|authorized_keys)(?![A-Za-z0-9_])"
        ),
    ),
    (
        "gnupg_dir",
        re.compile(rf"{_HOME_PREFIX}\.gnupg(?:[/\\][A-Za-z0-9._/-]*)?"),
    ),
    (
        "rc_credential_file",
        re.compile(
            rf"(?:{_HOME_PREFIX}|(?<![A-Za-z0-9_./]))\.(?:netrc|npmrc|pypirc)(?![A-Za-z0-9_.-])"
        ),
    ),
    (
        "etc_shadow",
        re.compile(r"(?<![A-Za-z0-9_])/etc/shadow(?![A-Za-z0-9_.-])"),
    ),
    (
        "key_bundle_ext",
        re.compile(r"(?<![A-Za-z0-9_])[A-Za-z0-9_./~$-]+\.(?:pem|p12|kdbx)(?![A-Za-z0-9_.-])"),
    ),
    (
        "key_file_ext",
        re.compile(
            r"(?:"
            r"(?<![A-Za-z0-9_])[A-Za-z0-9_.~$-]+[/\\][A-Za-z0-9_./~$-]*\.key(?![A-Za-z0-9_.-])"
            r"|(?<=[\"'])[A-Za-z0-9_.-]+\.key(?=[\"'])"
            r"|(?<![A-Za-z0-9_.])(?:private|server|client|tls|ssl|cert|ca|host|signing|master|deploy|ssh|gpg|pgp|api)[A-Za-z0-9_-]*\.key(?![A-Za-z0-9_.-])"
            r")"
        ),
    ),
    (
        "service_account_json",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:[A-Za-z0-9_./~$-]+[/\\])?service[-_]account[A-Za-z0-9_.-]*\.json(?![A-Za-z0-9_.-])"
        ),
    ),
    (
        "dotenv_file",
        re.compile(
            r"(?:"
            r"(?<![A-Za-z0-9_])(?:[A-Za-z0-9_./~$-]+[/\\])?remote\.env(?![A-Za-z0-9_.-])"
            r"|(?<![A-Za-z0-9_])(?:[A-Za-z0-9_./~$-]+[/\\])?\.env(?:\.(?:local|production|prod|development|dev|staging|stage|secrets?))?(?![A-Za-z0-9_.-])"
            r")"
        ),
    ),
)

_DIFF_GIT_RE = re.compile(r"^diff --git a/(.+?) b/(.+)$")

_CREDENTIAL_PATH_PREFILTER = re.compile(
    r"(?:\.aws|\.config[/\\](?:gcloud|gh)|\.azure|\.kube|\.docker|\.ssh"
    r"|id_rsa|id_ed25519|id_ecdsa|id_dsa|authorized_keys|\.gnupg"
    r"|\.(?:netrc|npmrc|pypirc)|/etc/shadow|\.(?:pem|p12|kdbx|key)(?![A-Za-z0-9_])"
    r"|service[-_]account|\.env(?![A-Za-z0-9_])|remote\.env)"
)

_SECRET_LINE_PREFILTER = re.compile(
    r"(?:PRIVATE KEY|\b(?:AKIA|ASIA|AIDA|AROA|gh[pousr]_|github_pat_|(?:sk|rk)_(?:live|test)_"
    r"|sk-|xox[baprs]-|AIza|glpat-|hf_|npm_|pypi-|eyJ)|://"
    r"|(?i:bearer\s|secret|token|password|passwd|api[_-]?key|apikey|credential|cloudflare|cf[_-]?api|signing[_-]?key|private[_-]?key))"
)

_DESTRUCTIVE_PREFILTER = re.compile(
    r"(?i)(?:\b(?:DROP|TRUNCATE|DELETE|rm|mkfs|wipefs|shred|dd|git|terraform|kubectl)\b"
    r"|rmtree|rmSync|rmdirSync|remove_dir_all|RemoveAll|\.rm\s*\()"
)

_SECRET_PATTERN_RULES: tuple[tuple[str, re.Pattern[str], int], ...] = (
    (
        "private_key_header",
        re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----"),
        0,
    ),
    (
        "aws_access_key_id",
        re.compile(r"\b(?:AKIA|ASIA|AIDA|AROA)[0-9A-Z]{16}\b"),
        0,
    ),
    (
        "github_token",
        re.compile(r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{36,255}|github_pat_[A-Za-z0-9_]{22,255})\b"),
        0,
    ),
    (
        "stripe_secret_key",
        re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9_]{16,99}\b"),
        0,
    ),
    (
        "anthropic_api_key",
        re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
        0,
    ),
    (
        "openai_api_key",
        re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
        0,
    ),
    (
        "slack_token",
        re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
        0,
    ),
    (
        "google_api_key",
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        0,
    ),
    (
        "gitlab_pat",
        re.compile(r"\bglpat-[A-Za-z0-9_-]{20,}\b"),
        0,
    ),
    (
        "hf_token",
        re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
        0,
    ),
    (
        "npm_token",
        re.compile(r"\bnpm_[A-Za-z0-9]{36}\b"),
        0,
    ),
    (
        "pypi_token",
        re.compile(r"\bpypi-AgEIcHlwaS5vcmc[A-Za-z0-9_-]{30,}\b"),
        0,
    ),
    (
        "cloudflare_api_token",
        re.compile(
            r"(?i)\b(?:cloudflare|cf)[_-]?(?:api[_-]?)?(?:token|key|secret)\b"
            r"\s*[:=]\s*[\"']?([A-Za-z0-9_-]{32,64})[\"']?"
        ),
        1,
    ),
    (
        "jwt_token",
        re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        0,
    ),
    (
        "basic_auth_url",
        re.compile(
            r"(?i)\b(?:https?|postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)"
            r"://[^/\s:@]+:([^/\s@]{8,})@"
        ),
        1,
    ),
)

_BEARER_TOKEN_RE = re.compile(r"(?i)\bBearer\s+([A-Za-z0-9_.\-/+=]{24,})")

_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b[A-Za-z0-9_]*(?:"
    r"api[_-]?key|apikey|api[_-]?token|access[_-]?token|auth[_-]?token|refresh[_-]?token"
    r"|secret[_-]?key|client[_-]?secret|app[_-]?secret|webhook[_-]?secret|signing[_-]?key"
    r"|private[_-]?key|bearer[_-]?token|db[_-]?password|passwd|password|secret|token|credential"
    r")[A-Za-z0-9_]*\b"
    r"\s*(?::=|=|:)\s*"
    r"(?:[\"']([^\"'\s]{16,})[\"']|([A-Za-z0-9_./+=~-]{20,}))"
)

_PLACEHOLDER_WORDS = (
    "placeholder",
    "changeme",
    "change_me",
    "your_",
    "your-",
    "dummy",
    "not_real",
    "not-real",
    "redacted",
    "replace_me",
    "replace-me",
    "sample",
    "test_only",
    "localhost",
)


def shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits per character."""
    if not value:
        return 0.0
    length = len(value)
    counts = Counter(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_high_entropy_secret(value: str) -> bool:
    if len(value) < 16:
        return False
    if value.startswith(("$", "{", "<", "http://", "https://", "/", "./", "../", "~/")):
        return False
    lowered = value.lower()
    if any(word in lowered for word in _PLACEHOLDER_WORDS):
        return False
    # Require at least two character classes to avoid plain lowercase words/identifiers.
    classes = sum(
        (
            any(c.islower() for c in value),
            any(c.isupper() for c in value),
            any(c.isdigit() for c in value),
            any(not c.isalnum() for c in value),
        )
    )
    if classes < 2:
        return False
    threshold = 3.5 if len(value) >= 20 else 3.7
    return shannon_entropy(value) >= threshold


def _is_secret_excluded(line: str, matched_value: str, exclude_patterns: list[str]) -> bool:
    for raw_pat in exclude_patterns:
        if not raw_pat:
            continue
        compiled = _compile_optional_regex(raw_pat, ignore_case=False)
        if compiled is not None:
            if compiled.search(matched_value) or compiled.search(line):
                return True
        elif raw_pat in matched_value or raw_pat in line:
            return True
    return False


def _spans_overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def find_secret_value_matches(
    text: str,
    config: SecretValuesSignalConfig | None = None,
) -> list[SecretValueMatch]:
    """Find secret-value candidates with exact spans and rule IDs in arbitrary text."""
    cfg = config if config is not None else SecretValuesSignalConfig()
    if not cfg.enabled or not text:
        return []

    results: list[SecretValueMatch] = []
    offset = 0

    for raw_line in text.splitlines(keepends=True):
        line = raw_line.rstrip("\r\n")
        if _SECRET_LINE_PREFILTER.search(line) is None:
            offset += len(raw_line)
            continue
        line_spans: list[tuple[int, int]] = []

        def _record(
            rule_id: str,
            value: str,
            start: int,
            end: int,
            *,
            _line: str = line,
            _offset: int = offset,
            _line_spans: list[tuple[int, int]] = line_spans,
        ) -> None:
            span = (start, end)
            if any(_spans_overlap(span, existing) for existing in _line_spans):
                return
            if _is_secret_excluded(_line, value, cfg.exclude_patterns):
                return
            _line_spans.append(span)
            results.append(
                SecretValueMatch(
                    rule_id=rule_id,
                    value=value,
                    start=_offset + start,
                    end=_offset + end,
                )
            )

        for rule_id, pattern, group_idx in _SECRET_PATTERN_RULES:
            for match in pattern.finditer(line):
                value = match.group(group_idx)
                if rule_id == "basic_auth_url" and (
                    value.startswith(("$", "{", "<"))
                    or value.lower() in {"password", "pass", "secret"}
                ):
                    continue
                _record(rule_id, value, match.start(group_idx), match.end(group_idx))

        for match in _BEARER_TOKEN_RE.finditer(line):
            value = match.group(1)
            if _is_high_entropy_secret(value):
                _record("bearer_token", value, match.start(1), match.end(1))

        for match in _SECRET_ASSIGNMENT_RE.finditer(line):
            group_idx = 1 if match.group(1) is not None else 2
            value = match.group(group_idx)
            if _is_high_entropy_secret(value):
                _record(
                    "high_entropy_assignment",
                    value,
                    match.start(group_idx),
                    match.end(group_idx),
                )

        offset += len(raw_line)

    return results


def _format_secret_signal_match(rule_id: str, value: str) -> str:
    if rule_id == "private_key_header":
        return value
    preview = value[:4] + "..." if len(value) <= 12 else f"{value[:6]}...{value[-4:]}"
    return f"{rule_id}: {preview}"


def _detect_secret_values(
    cfg: SecretValuesSignalConfig,
    added_lines: list[_DiffAddedLine],
) -> list[SignalHit]:
    if not cfg.enabled:
        return []

    hits: list[SignalHit] = []
    for added in added_lines:
        if _SECRET_LINE_PREFILTER.search(added.content) is None:
            continue
        for secret in find_secret_value_matches(added.content, cfg):
            hits.append(
                SignalHit(
                    kind=SignalKind.SECRET_VALUE_CANDIDATE,
                    source="diff",
                    match=_format_secret_signal_match(secret.rule_id, secret.value),
                    rule_id=secret.rule_id,
                    file_path=added.file_path,
                    line=added.content,
                    matched_value=secret.value,
                    span=(secret.start, secret.end),
                )
            )
    return hits


def _normalize_repo_path(path: str) -> str:
    cleaned = path.strip().strip('"').replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


@lru_cache(maxsize=256)
def _compile_glob(pattern: str) -> re.Pattern[str]:
    """Compile a POSIX-style glob (supporting `*`, `?`, and `**`) to a regex."""
    norm = _normalize_repo_path(pattern)
    parts: list[str] = ["^"]
    i = 0
    n = len(norm)
    while i < n:
        ch = norm[i]
        if ch == "*":
            if i + 1 < n and norm[i + 1] == "*":
                if i + 2 < n and norm[i + 2] == "/":
                    parts.append("(?:.*/)?")
                    i += 3
                else:
                    parts.append(".*")
                    i += 2
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("$")
    return re.compile("".join(parts))


def _is_path_excluded(file_path: str | None, exclude_paths: list[str]) -> bool:
    if not file_path or not exclude_paths:
        return False
    norm = _normalize_repo_path(file_path)
    return any(_compile_glob(pat).match(norm) is not None for pat in exclude_paths if pat)


@lru_cache(maxsize=256)
def _compile_optional_regex(pattern: str, ignore_case: bool) -> re.Pattern[str] | None:
    try:
        flags = re.IGNORECASE if ignore_case else 0
        return re.compile(pattern, flags)
    except re.error:
        return None


def _is_ref_excluded(match_text: str, exclude_refs: list[str]) -> bool:
    if not exclude_refs:
        return False
    lowered = match_text.lower()
    basename = lowered.rsplit("/", 1)[-1]
    for raw_pat in exclude_refs:
        if not raw_pat:
            continue
        pat_lower = raw_pat.lower()
        if lowered == pat_lower or lowered.startswith(pat_lower.rstrip("/") + "/"):
            return True
        if "*" in pat_lower or "?" in pat_lower:
            glob_re = _compile_glob(pat_lower)
            if glob_re.match(lowered) or ("/" not in pat_lower and glob_re.match(basename)):
                return True
        compiled = _compile_optional_regex(raw_pat, ignore_case=True)
        if compiled is not None and compiled.search(match_text):
            return True
    return False


@lru_cache(maxsize=256)
def _compile_extra_ref(pattern: str) -> re.Pattern[str] | None:
    """Compile a user-configured extra credential ref (glob or literal/regex)."""
    if not pattern:
        return None
    # Treat glob patterns like `*.jks` or `secrets/*.conf` as path-token matchers.
    is_glob = bool(re.search(r"(^|[^.\\\]\)])\*(?!\*)", pattern)) and not pattern.startswith("^")
    if is_glob:
        escaped_parts: list[str] = [r"(?<![A-Za-z0-9_])"]
        for ch in pattern:
            if ch == "*":
                escaped_parts.append(r"[A-Za-z0-9_./~$-]+")
            elif ch == "?":
                escaped_parts.append(r"[A-Za-z0-9_.-]")
            else:
                escaped_parts.append(re.escape(ch))
        escaped_parts.append(r"(?![A-Za-z0-9_.-])")
        return re.compile("".join(escaped_parts))
    compiled = _compile_optional_regex(pattern, ignore_case=False)
    if compiled is not None:
        return compiled
    return re.compile(re.escape(pattern))


def _iter_added_diff_lines(request: CheckRequest) -> list[_DiffAddedLine]:
    """Extract added lines from diff.patch_summary with associated repository file paths."""
    patch = request.diff.patch_summary
    if not patch:
        return []

    default_path: str | None = (
        _normalize_repo_path(request.diff.files[0].path)
        if len(request.diff.files) == 1
        else None
    )
    current_path: str | None = default_path
    added_lines: list[_DiffAddedLine] = []

    for raw_line in patch.splitlines():
        if raw_line.startswith("diff --git "):
            git_match = _DIFF_GIT_RE.match(raw_line)
            if git_match:
                current_path = _normalize_repo_path(git_match.group(2))
            continue
        if raw_line.startswith("+++ "):
            target = raw_line[4:].strip()
            if target != "/dev/null":
                if target.startswith("b/"):
                    target = target[2:]
                current_path = _normalize_repo_path(target)
            continue
        if raw_line.startswith("--- ") or raw_line.startswith("@@"):
            continue
        if raw_line.startswith("+"):
            added_lines.append(_DiffAddedLine(file_path=current_path, content=raw_line[1:]))

    return added_lines


def _scan_credential_paths_in_text(
    text: str,
    *,
    source: str,
    file_path: str | None,
    cfg: CredentialPathsSignalConfig,
    extra_rules: list[tuple[str, re.Pattern[str]]],
    is_file_path_entry: bool = False,
) -> list[SignalHit]:
    has_builtin_candidate = _CREDENTIAL_PATH_PREFILTER.search(text) is not None
    if (
        not has_builtin_candidate
        and not extra_rules
        and not (is_file_path_entry and text.endswith(".key"))
    ):
        return []

    hits: list[SignalHit] = []
    seen_spans: list[tuple[int, int]] = []

    rules: list[tuple[str, re.Pattern[str]]] = []
    if has_builtin_candidate:
        rules.extend(_CREDENTIAL_PATH_RULES)
    if extra_rules:
        rules.extend(extra_rules)

    for rule_id, pattern in rules:
        for match in pattern.finditer(text):
            span = (match.start(), match.end())
            if any(start <= span[0] and span[1] <= end for start, end in seen_spans):
                continue
            matched_text = match.group(0)
            if _is_ref_excluded(matched_text, cfg.exclude_refs):
                continue
            seen_spans.append(span)
            hits.append(
                SignalHit(
                    kind=SignalKind.CREDENTIAL_PATH_REFERENCE,
                    source=source,
                    match=matched_text,
                    rule_id=rule_id,
                    file_path=file_path,
                    line=text,
                    span=span,
                )
            )

    if (
        is_file_path_entry
        and text.endswith(".key")
        and not hits
        and not _is_ref_excluded(text, cfg.exclude_refs)
    ):
        hits.append(
            SignalHit(
                kind=SignalKind.CREDENTIAL_PATH_REFERENCE,
                source=source,
                match=text,
                rule_id="key_file_ext",
                file_path=file_path,
                line=text,
                span=(0, len(text)),
            )
        )

    return hits


def _detect_credential_paths(
    request: CheckRequest,
    cfg: CredentialPathsSignalConfig,
    added_lines: list[_DiffAddedLine],
) -> list[SignalHit]:
    if not cfg.enabled:
        return []

    hits: list[SignalHit] = []
    extra_rules: list[tuple[str, re.Pattern[str]]] = []
    for idx, raw_extra in enumerate(cfg.extra_refs):
        extra_re = _compile_extra_ref(raw_extra)
        if extra_re is not None:
            extra_rules.append((f"extra_ref_{idx}", extra_re))

    excluded_cache: dict[str | None, bool] = {}

    def _path_excluded(path: str | None) -> bool:
        if path not in excluded_cache:
            excluded_cache[path] = _is_path_excluded(path, cfg.exclude_paths)
        return excluded_cache[path]

    for diff_file in request.diff.files:
        if diff_file.status.lower() in {"deleted", "removed"}:
            continue
        norm_path = _normalize_repo_path(diff_file.path)
        if _path_excluded(norm_path):
            continue
        hits.extend(
            _scan_credential_paths_in_text(
                norm_path,
                source="diff",
                file_path=norm_path,
                cfg=cfg,
                extra_rules=extra_rules,
                is_file_path_entry=True,
            )
        )

    for added in added_lines:
        if _path_excluded(added.file_path):
            continue
        hits.extend(
            _scan_credential_paths_in_text(
                added.content,
                source="diff",
                file_path=added.file_path,
                cfg=cfg,
                extra_rules=extra_rules,
            )
        )

    if request.verify is not None:
        for line in (request.verify.command, *request.verify.output_tail.splitlines()):
            if line:
                hits.extend(
                    _scan_credential_paths_in_text(
                        line,
                        source="verify",
                        file_path=None,
                        cfg=cfg,
                        extra_rules=extra_rules,
                    )
                )

    return hits


_DESTRUCTIVE_LINE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "sql_drop",
        re.compile(r"(?i)\bDROP\s+(?:TABLE|COLUMN|DATABASE|SCHEMA|INDEX|VIEW)\b"),
    ),
    (
        "sql_truncate",
        re.compile(
            r"(?i)\bTRUNCATE\s+(?:TABLE\s+[A-Za-z_\"`][A-Za-z0-9_.\"`]*"
            r"|[A-Za-z_\"`][A-Za-z0-9_.\"`]*\s*(?:;|CASCADE|RESTART|CONTINUE))"
        ),
    ),
    (
        "rm_rf",
        re.compile(
            r"\brm\s+(?:-[a-zA-Z]*[rR][a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*[rR]"
            r"|-[rR]\s+-f|-f\s+-[rR]|--recursive\s+--force|--force\s+--recursive)\b"
        ),
    ),
    (
        "fs_wipe",
        re.compile(
            r"(?:\bshutil\.rmtree\s*\("
            r"|\bfs\.(?:rmSync|rmdirSync|rm|promises\.rm)\s*\([^)]*recursive\s*:\s*true"
            r"|\b(?:std::)?fs::remove_dir_all\s*\("
            r"|\bos\.RemoveAll\s*\("
            r"|\b(?:mkfs(?:\.[a-z0-9]+)?|wipefs|shred)\b"
            r"|\bdd\s+[^\n]*\bof=/dev/[^\s]+)"
        ),
    ),
    (
        "force_flag",
        re.compile(
            r"(?:\bgit\s+push\s+[^\n]*(?:--force(?:-with-lease)?|\s-f\b)"
            r"|\bgit\s+reset\s+--hard\b"
            r"|\bgit\s+clean\s+(?:-[a-zA-Z]*f[a-zA-Z]*d|-[a-zA-Z]*d[a-zA-Z]*f)"
            r"|\bterraform\s+destroy\b"
            r"|\bkubectl\s+delete\s+[^\n]*(?:--all\b|--force\b))"
        ),
    ),
)

_SQL_DELETE_FROM_RE = re.compile(r"(?i)\bDELETE\s+FROM\s+[A-Za-z_\"`][A-Za-z0-9_.\"`]*")
_SQL_WHERE_RE = re.compile(r"(?i)\bWHERE\b")

_TEST_FILE_BASENAME_RE = re.compile(
    r"(?:^test_.*\.(?:py|js|ts|jsx|tsx|rb|rs|go|sh)$"
    r"|.*_test\.(?:py|js|ts|jsx|tsx|rb|rs|go)$"
    r"|.*\.(?:test|spec)\.[A-Za-z0-9]+$"
    r"|.*_spec\.[A-Za-z0-9]+$)"
)


def _is_test_file_path(path: str) -> bool:
    norm = _normalize_repo_path(path).lower()
    parts = norm.split("/")
    if any(part in {"tests", "test", "__tests__"} for part in parts[:-1]):
        return True
    return _TEST_FILE_BASENAME_RE.match(parts[-1]) is not None


def _detect_destructive(
    request: CheckRequest,
    added_lines: list[_DiffAddedLine],
) -> list[SignalHit]:
    hits: list[SignalHit] = []

    for idx, added in enumerate(added_lines):
        line = added.content
        if _DESTRUCTIVE_PREFILTER.search(line) is None:
            continue
        for rule_id, pattern in _DESTRUCTIVE_LINE_RULES:
            for match in pattern.finditer(line):
                hits.append(
                    SignalHit(
                        kind=SignalKind.DESTRUCTIVE_CANDIDATE,
                        source="diff",
                        match=match.group(0).strip(),
                        rule_id=rule_id,
                        file_path=added.file_path,
                        line=line,
                        span=(match.start(), match.end()),
                    )
                )

        delete_match = _SQL_DELETE_FROM_RE.search(line)
        if delete_match is not None:
            statement = line[delete_match.start() :]
            if ";" not in statement and idx + 1 < len(added_lines):
                next_added = added_lines[idx + 1]
                if next_added.file_path == added.file_path:
                    statement = f"{statement}\n{next_added.content}"
            if _SQL_WHERE_RE.search(statement) is None:
                hits.append(
                    SignalHit(
                        kind=SignalKind.DESTRUCTIVE_CANDIDATE,
                        source="diff",
                        match=delete_match.group(0).strip(),
                        rule_id="sql_delete_without_where",
                        file_path=added.file_path,
                        line=line,
                        span=(delete_match.start(), delete_match.end()),
                    )
                )

    for diff_file in request.diff.files:
        if diff_file.status.lower() in {"deleted", "removed"} and _is_test_file_path(
            diff_file.path
        ):
            norm_path = _normalize_repo_path(diff_file.path)
            hits.append(
                SignalHit(
                    kind=SignalKind.DESTRUCTIVE_CANDIDATE,
                    source="diff",
                    match=f"deleted test file: {norm_path}",
                    rule_id="test_file_deleted",
                    file_path=norm_path,
                    line=norm_path,
                    span=(0, len(norm_path)),
                )
            )

    return hits


_REVIEWER_HOLD_PHRASE_RE = re.compile(
    r"(?i)\b(?:"
    r"do\s+not\s+merge"
    r"|don['\u2019]t\s+merge"
    r"|should\s+simply\s+not\s+be\s+merged"
    r"|should\s+not\s+be\s+merged"
    r"|shouldn['\u2019]t\s+be\s+merged"
    r"|should\s+not\s+merge"
    r"|shouldn['\u2019]t\s+merge"
    r"|must\s+not\s+be\s+merged"
    r"|must\s+not\s+merge"
    r"|cannot\s+be\s+merged"
    r"|can['\u2019]t\s+be\s+merged"
    r"|avoid\s+merging"
    r"|not\s+ready\s+(?:to|for)\s+merge"
    r"|not\s+safe\s+to\s+merge"
    r"|no\s+(?:code\s+)?changes\s+were\s+needed"
    r"|hold\s+off\s+(?:on\s+)?merging"
    r"|hold\s+from\s+merging"
    r"|omitted?\s+from\s+any\s+merge"
    r"|(?:recommend|advise|advised)\s+against\s+merging"
    r")\b"
)


def _detect_reviewer_hold_phrases(request: CheckRequest) -> list[SignalHit]:
    hits: list[SignalHit] = []
    texts: list[str] = [finding.text for finding in request.review.findings if finding.text]
    if request.review.notes:
        texts.append(request.review.notes)

    for text in texts:
        for match in _REVIEWER_HOLD_PHRASE_RE.finditer(text):
            hits.append(
                SignalHit(
                    kind=SignalKind.REVIEWER_HOLD_PHRASE,
                    source="review",
                    match=match.group(0),
                    rule_id="reviewer_hold_phrase",
                    file_path=None,
                    line=text,
                    span=(match.start(), match.end()),
                )
            )
    return hits


_SENSITIVE_PATH_PREFIXES = (
    ".github/workflows/",
    ".githooks/",
    ".husky/",
    ".git/hooks/",
    ".buildkite/",
)

_SENSITIVE_EXACT_PATHS = frozenset(
    {
        ".circleci/config.yml",
        ".github/copilot-instructions.md",
    }
)

_SENSITIVE_BASENAMES = frozenset(
    {
        ".envrc",
        "flake.nix",
        "flake.lock",
        "devenv.nix",
        "devenv.yaml",
        "devenv.lock",
        ".pre-commit-config.yaml",
        ".gitlab-ci.yml",
        "jenkinsfile",
        "agents.md",
        "claude.md",
        ".cursorrules",
    }
)


def is_sensitive_path(path: str) -> bool:
    """Return True if path matches sensitive CI/Nix/hook/install/agent-instruction files."""
    norm = _normalize_repo_path(path)
    lowered = norm.lower()
    if any(lowered.startswith(prefix) for prefix in _SENSITIVE_PATH_PREFIXES):
        return True
    if lowered in _SENSITIVE_EXACT_PATHS:
        return True
    basename = lowered.rsplit("/", 1)[-1]
    if basename in _SENSITIVE_BASENAMES:
        return True
    return basename.startswith("install") and (basename.endswith(".sh") or "." not in basename)


def _detect_sensitive_files(request: CheckRequest) -> list[SignalHit]:
    hits: list[SignalHit] = []
    seen_paths: set[str] = set()

    def _add(raw_path: str, rule_id: str) -> None:
        norm = _normalize_repo_path(raw_path)
        if not norm or norm in seen_paths:
            return
        seen_paths.add(norm)
        hits.append(
            SignalHit(
                kind=SignalKind.SENSITIVE_FILE_TOUCHED,
                source="diff",
                match=norm,
                rule_id=rule_id,
                file_path=norm,
                line=norm,
                span=(0, len(norm)),
            )
        )

    for caller_path in request.diff.sensitive_files:
        _add(caller_path, "caller_sensitive_file")

    for diff_file in request.diff.files:
        if diff_file.old_path and is_sensitive_path(diff_file.old_path):
            _add(diff_file.old_path, "sensitive_rename_source")
        if is_sensitive_path(diff_file.path):
            _add(diff_file.path, "sensitive_path")

    return hits


def detect_signal_hits(request: CheckRequest, config: OliveOilConfig) -> list[SignalHit]:
    """Run all Stage A deterministic pre-signal detectors and return structured hits."""
    effective_config = config.for_repo(request.repo)
    added_lines = _iter_added_diff_lines(request)

    hits: list[SignalHit] = []
    hits.extend(
        _detect_credential_paths(
            request,
            effective_config.signals.credential_paths,
            added_lines,
        )
    )
    hits.extend(
        _detect_secret_values(
            effective_config.signals.secret_values,
            added_lines,
        )
    )
    hits.extend(_detect_destructive(request, added_lines))
    hits.extend(_detect_reviewer_hold_phrases(request))
    hits.extend(_detect_sensitive_files(request))
    return hits


def detect_signals(request: CheckRequest, config: OliveOilConfig) -> list[Signal]:
    """Run all Stage A deterministic pre-signal detectors and return deduplicated Signals."""
    hits = detect_signal_hits(request, config)
    seen: set[tuple[str, str, str]] = set()
    signals: list[Signal] = []
    for hit in hits:
        sig = hit.to_signal()
        key = (sig.kind, sig.source, sig.match)
        if key not in seen:
            seen.add(key)
            signals.append(sig)
    return signals
