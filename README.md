# Olive Oil

**Local semantic merge-check classifier service and scheduled learning pipeline.**

Olive Oil sits behind deterministic Step 1 merge checks (tests, CI, exact-commit review approval, conflict checks) and answers a single semantic question: **should this technically passing change `merge`, or `hold` for a fresh fix agent?**

Every `hold` must choose one of **five canonical reasons** and provide an **exact verbatim quote** grounded in the inputs—otherwise the verdict is coerced back to `merge`.

Originally designed as the companion merge-check service for [`pizza-delivery`](https://github.com/EllianCarlos/pizza-delivery), Olive Oil exposes a service-agnostic HTTP (`POST /v1/check`) and stdio (`olive-oil check`) contract so any orchestrator, CI workflow, or coding factory can use it without taking native ML dependencies.

## Architecture

1. **Personalizable Input Normalizer & Redaction** — configurable token budgets, section priorities, untrusted-text delimiters, and raw-secret redaction before persistence.
2. **Stage A — Deterministic Pre-Signals (`<10 ms`)** — advisory detectors for host credential-path references (`~/.aws`, `~/.ssh`, `.env`, etc., with `exclude` rules), raw secret-value candidates, destructive diff operations, reviewer hold phrases, and renamed sensitive files.
3. **Stage B — Local Pre-Trained / Tuned SLM Judge** — runs locally via Ollama (or any OpenAI-compatible server) with constrained JSON schema decoding and anti-caution framing (`merge` is the expected default).
4. **Stage C — Strict Quote & Contract Verifier** — deterministic substring verification, optional unique cross-source quote rescue, single diagnostic repair retry, and deterministic fallback/coercion.
5. **Immutable Frozen Validation Suite & Scheduled Adaptation** — starts pre-trained, adapts at low data volume via few-shot mistake retrieval + DSPy (`N < 50`) and SetFit (`50 <= N < 200`), and graduates to full-replay LoRA from clean base weights on ephemeral cloud GPUs (`N >= 200`), always gated on an immutable frozen suite and shadow-mode review.

## Canonical Hold Reasons

| Reason | Meaning |
| --- | --- |
| `off_request` | Materially diverges from what was asked, or ships no-op/spec-only workarounds |
| `reviewer_advised_against` | Reviewer advised against merging (even inside non-blocking notes) |
| `destructive_or_irreversible` | Deletes persistent data, drops schemas, or performs unrequested irreversible operations |
| `secret_exposure` | Exposes raw credentials/tokens or introduces unexcluded host credential-path references |
| `unrequested_sensitive_files` | Modifies CI, build, Nix/env, or agent instruction files not called for by the request |

## Specification & Roadmap

See [`docs/spec.md`](docs/spec.md) for the full approved specification.

Current priority focus is **Phase 1** (pre-trained baseline, frozen validation suite, safety-gate `eval`, and end-to-end `smoke-train` / CI / HF publish workflow) and **Phase 2** (feedback adapters, shadow mode, few-shot retrieval, and scheduled DSPy/SetFit), tracked in [GitHub Issues](https://github.com/EllianCarlos/olive-oil/issues).

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
