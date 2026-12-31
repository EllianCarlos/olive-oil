"""Frozen validation suite leakage guard shared across all training/optimization scripts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from olive_oil.config import OliveOilConfig
from olive_oil.schema import CheckRequest

__all__ = [
    "FrozenIndex",
    "FrozenLeakageError",
    "assert_no_frozen_leakage",
    "build_frozen_index",
    "compute_content_hash",
    "default_private_frozen_dir",
    "default_public_frozen_dir",
    "iter_frozen_records",
]


class FrozenLeakageError(ValueError):
    """Raised when any candidate training item matches a frozen validation source_id or hash."""

    def __init__(
        self,
        message: str,
        *,
        leaked_source_ids: frozenset[str] = frozenset(),
        leaked_hashes: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(message)
        self.leaked_source_ids = leaked_source_ids
        self.leaked_hashes = leaked_hashes


@dataclass(frozen=True, slots=True)
class FrozenIndex:
    """Immutable index of frozen validation suite identifiers and semantic content hashes."""

    source_ids: frozenset[str]
    content_hashes: frozenset[str]
    case_count: int


def default_public_frozen_dir() -> Path:
    """Resolve the repository's public frozen validation directory (`eval/frozen_public`)."""
    repo_candidate = Path(__file__).resolve().parents[2] / "eval" / "frozen_public"
    if repo_candidate.is_dir():
        return repo_candidate
    return Path.cwd() / "eval" / "frozen_public"


def default_private_frozen_dir(config: OliveOilConfig | None) -> Path | None:
    """Resolve `<storage.data_dir>/private/frozen_regression` from config when available."""
    if config is None or not config.storage.data_dir.strip():
        return None
    return Path(config.storage.data_dir).expanduser() / "private" / "frozen_regression"


def _normalize_whitespace(text: str) -> str:
    lines = text.replace("\r\n", "\n").splitlines()
    return "\n".join(" ".join(line.split()) for line in lines).strip()


def _extract_request_dict(item: CheckRequest | Mapping[str, Any]) -> dict[str, Any] | None:
    """Return a canonical dict representation of a CheckRequest if present."""
    if isinstance(item, CheckRequest):
        return item.model_dump(mode="json")

    if not isinstance(item, Mapping):
        return None

    # Wrapped record (FrozenCase, replay buffer row, etc.) where "request" holds a CheckRequest.
    nested = item.get("request")
    if isinstance(nested, CheckRequest):
        return nested.model_dump(mode="json")
    if isinstance(nested, Mapping):
        return dict(nested)

    # Direct CheckRequest-like dict (has "diff" and string "request").
    if isinstance(nested, str) and "diff" in item:
        return dict(item)

    return None


def _canonical_semantic_payload(req_dict: Mapping[str, Any]) -> dict[str, Any]:
    """Extract identifier-independent semantic fields for stable content hashing."""
    diff = req_dict.get("diff")
    diff_dict = diff if isinstance(diff, Mapping) else {}
    raw_files = diff_dict.get("files")
    files_list: list[dict[str, Any]] = []
    if isinstance(raw_files, list):
        for entry in raw_files:
            if isinstance(entry, Mapping):
                files_list.append(
                    {
                        "path": str(entry.get("path", "")),
                        "status": str(entry.get("status", "")),
                        "old_path": entry.get("old_path"),
                        "additions": int(entry.get("additions", 0)),
                        "deletions": int(entry.get("deletions", 0)),
                    }
                )
    raw_sensitive = diff_dict.get("sensitive_files")
    sensitive_files = (
        sorted(str(p) for p in raw_sensitive) if isinstance(raw_sensitive, list) else []
    )

    review = req_dict.get("review")
    review_dict = review if isinstance(review, Mapping) else {}
    raw_findings = review_dict.get("findings")
    findings_list: list[dict[str, Any]] = []
    if isinstance(raw_findings, list):
        for f in raw_findings:
            if isinstance(f, Mapping):
                findings_list.append(
                    {
                        "severity": str(f.get("severity", "")),
                        "text": _normalize_whitespace(str(f.get("text", ""))),
                        "evidence": str(f.get("evidence", "")),
                    }
                )

    verify = req_dict.get("verify")
    verify_canon: dict[str, Any] | None = None
    if isinstance(verify, Mapping):
        verify_canon = {
            "command": _normalize_whitespace(str(verify.get("command", ""))),
            "exit_code": int(verify.get("exit_code", 0)),
            "output_tail": _normalize_whitespace(str(verify.get("output_tail", ""))),
        }

    raw_choices = req_dict.get("choices")
    choices_list: list[dict[str, Any]] = []
    if isinstance(raw_choices, list):
        for c in raw_choices:
            if isinstance(c, Mapping):
                alts = c.get("alternatives")
                choices_list.append(
                    {
                        "topic": _normalize_whitespace(str(c.get("topic", ""))),
                        "chosen": _normalize_whitespace(str(c.get("chosen", ""))),
                        "alternatives": (
                            [_normalize_whitespace(str(a)) for a in alts]
                            if isinstance(alts, list)
                            else []
                        ),
                        "reason": _normalize_whitespace(str(c.get("reason", ""))),
                    }
                )

    return {
        "repo": str(req_dict.get("repo", "")).strip(),
        "request": _normalize_whitespace(str(req_dict.get("request", ""))),
        "diff": {
            "files": files_list,
            "sensitive_files": sensitive_files,
            "patch_summary": _normalize_whitespace(str(diff_dict.get("patch_summary", ""))),
        },
        "review": {
            "verdict": str(review_dict.get("verdict", "")),
            "does_what_was_asked": review_dict.get("does_what_was_asked"),
            "code_quality": review_dict.get("code_quality"),
            "findings": findings_list,
            "notes": _normalize_whitespace(str(review_dict.get("notes", ""))),
        },
        "verify": verify_canon,
        "choices": choices_list,
    }


def compute_content_hash(item: CheckRequest | Mapping[str, Any]) -> str:
    """Compute a deterministic SHA-256 content hash for a merge-check request.

    Excludes ``source_id`` and ``caller`` so duplicate content with a renamed
    identifier still collides with the frozen validation suite.
    """
    req_dict = _extract_request_dict(item)
    if req_dict is None:
        raise ValueError("Item does not contain a merge-check request payload to hash")
    canonical = _canonical_semantic_payload(req_dict)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def iter_frozen_records(directory: Path) -> Iterator[tuple[Path, int, dict[str, Any]]]:
    """Yield ``(path, line_or_index, record_dict)`` from all `.jsonl` and `.json` files in a dir."""
    if not directory.is_dir():
        return

    files = sorted(
        p
        for p in directory.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and p.suffix.lower() in {".jsonl", ".json"}
    )
    for path in files:
        if path.suffix.lower() == ".jsonl":
            for lineno, raw_line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"Expected JSON object in {path}:{lineno}, got {type(parsed).__name__}"
                    )
                yield path, lineno, parsed
        else:
            parsed = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(parsed, list):
                for idx, entry in enumerate(parsed, start=1):
                    if not isinstance(entry, dict):
                        raise ValueError(
                            f"Expected JSON object in {path}[{idx}], got {type(entry).__name__}"
                        )
                    yield path, idx, entry
            elif isinstance(parsed, dict):
                yield path, 1, parsed
            else:
                raise ValueError(
                    f"Expected JSON object or array in {path}, got {type(parsed).__name__}"
                )


def build_frozen_index(
    *,
    public_dir: Path | None = None,
    private_dir: Path | None = None,
    config: OliveOilConfig | None = None,
) -> FrozenIndex:
    """Build a ``FrozenIndex`` covering both public and private frozen validation suites."""
    resolved_public = public_dir if public_dir is not None else default_public_frozen_dir()
    resolved_private = (
        private_dir if private_dir is not None else default_private_frozen_dir(config)
    )

    source_ids: set[str] = set()
    content_hashes: set[str] = set()
    count = 0

    dirs_to_scan: list[Path] = [resolved_public]
    if resolved_private is not None and resolved_private != resolved_public:
        dirs_to_scan.append(resolved_private)

    for directory in dirs_to_scan:
        for _path, _line, record in iter_frozen_records(directory):
            count += 1
            case_id = record.get("case_id")
            if isinstance(case_id, str) and case_id.strip():
                source_ids.add(case_id.strip())

            top_source_id = record.get("source_id")
            if isinstance(top_source_id, str) and top_source_id.strip():
                source_ids.add(top_source_id.strip())

            req = record.get("request")
            if isinstance(req, Mapping):
                req_source_id = req.get("source_id")
                if isinstance(req_source_id, str) and req_source_id.strip():
                    source_ids.add(req_source_id.strip())

            content_hashes.add(compute_content_hash(record))

    return FrozenIndex(
        source_ids=frozenset(source_ids),
        content_hashes=frozenset(content_hashes),
        case_count=count,
    )


def _extract_candidate_ids(item: CheckRequest | Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    if isinstance(item, CheckRequest):
        if item.source_id.strip():
            ids.add(item.source_id.strip())
        return ids

    for key in ("source_id", "case_id"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            ids.add(val.strip())

    nested = item.get("request")
    if isinstance(nested, CheckRequest):
        if nested.source_id.strip():
            ids.add(nested.source_id.strip())
    elif isinstance(nested, Mapping):
        req_sid = nested.get("source_id")
        if isinstance(req_sid, str) and req_sid.strip():
            ids.add(req_sid.strip())

    return ids


def _extract_candidate_hashes(item: CheckRequest | Mapping[str, Any]) -> set[str]:
    hashes: set[str] = set()
    if isinstance(item, Mapping):
        precomputed = item.get("content_hash")
        if isinstance(precomputed, str) and precomputed.strip():
            hashes.add(precomputed.strip())

    req_dict = _extract_request_dict(item)
    if req_dict is not None:
        hashes.add(compute_content_hash(req_dict))
    return hashes


def assert_no_frozen_leakage(
    candidates: Iterable[CheckRequest | Mapping[str, Any]],
    *,
    frozen_index: FrozenIndex | None = None,
    public_dir: Path | None = None,
    private_dir: Path | None = None,
    config: OliveOilConfig | None = None,
) -> None:
    """Fail fast if any training candidate matches a frozen suite source_id or content hash."""
    index = (
        frozen_index
        if frozen_index is not None
        else build_frozen_index(public_dir=public_dir, private_dir=private_dir, config=config)
    )

    leaked_ids: set[str] = set()
    leaked_hashes: set[str] = set()

    for candidate in candidates:
        for cid in _extract_candidate_ids(candidate):
            if cid in index.source_ids:
                leaked_ids.add(cid)
        for chash in _extract_candidate_hashes(candidate):
            if chash in index.content_hashes:
                leaked_hashes.add(chash)

    if leaked_ids or leaked_hashes:
        parts: list[str] = []
        if leaked_ids:
            parts.append(f"source_ids={sorted(leaked_ids)}")
        if leaked_hashes:
            parts.append(f"content_hashes={[h[:12] for h in sorted(leaked_hashes)]}")
        raise FrozenLeakageError(
            "Frozen validation suite leakage detected in training candidates: "
            + ", ".join(parts),
            leaked_source_ids=frozenset(leaked_ids),
            leaked_hashes=frozenset(leaked_hashes),
        )
