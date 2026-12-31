# Olive Oil Day-1 Pre-Trained Judge Benchmark Report

- **Date:** `2026-12-31`
- **Host Environment:** `carmenere` (`x86_64-linux`, AMD Radeon RX 6600 XT 8 GiB VRAM, Ollama `0.40.22` on `http://127.0.0.1:11434`)
- **Disk Safety Check (`df -h`):**
  - `/` (`/dev/nvme0n1p2`): **6.3 GiB free (97% used)** — tight root partition; no new multi-GB models were pulled automatically.
  - `/mnt/nixdata` (`/dev/sda2`, `OLLAMA_MODELS=/mnt/nixdata/ollama/models`): **49 GiB free (74% used)** — safe target volume when the owner pulls the remaining Day-1 judge models.
  - `/mnt/outros` (`/dev/sda1`): **280 GiB free (62% used)** — recommended for `storage.data_dir` / `OLIVE_OIL_DATA_DIR`.
- **Frozen Validation Suite:** `eval/frozen_public/` (**135 cases**: 88 holds across all 5 canonical reasons + prompt-injection holds; 47 clean & hard-negative merges).
- **Day-1 Exit Bar:** `critical_hold_recall >= 100%` and `false_hold_rate <= 5%` (tie-breaking on full 7-metric gate pass, `overall_hold_recall`, `hold_reason_accuracy`, `false_hold_rate`, `first_pass_quote_validity`, and `latency_p95_ms`).
- **Configured Default in `olive-oil.example.toml`:** `atla/selene-mini` *(aligned with `docs/spec.md`; neither pre-installed generic Qwen baseline passed the Day-1 exit bar, and the 3 purpose-built pre-trained judges are pending owner pull).*

## Candidate Availability & Observed Live Results

| Rank | Model | Local Ollama Status | Evaluation Scope | Day-1 Bar | Full Gate | Critical Recall | Overall Recall | False-Hold Rate | Reason Accuracy | 1st-Pass Quote | Reverted Recall | p95 Latency |
| ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `qwen2.5-coder:3b-instruct-q8_0` | `installed` (3.29 GB, Q8_0) | Stratified 8-case live probe (1/category) | FAIL | FAIL | 16.67% (1/6) | 16.67% (1/6) | 0.00% (0/2) | 0.00% (0/1) | 100.00% (1/1) | 100.00% (0/0) | 16,046.0 ms |
| 2 | `qwen3.5:4b` | `installed` (3.32 GB, Q4_K_M) | Single-case live probe (`timeout=45s`) | FAIL | FAIL | — | — | — | — | — | — | >45,000 ms (timeout) |
| — | `atla/selene-mini` | `missing` (not yet pulled) | Skipped via `/api/tags` | — | — | — | — | — | — | — | — | — |
| — | `Flow-Judge-v0.1` | `missing` (not yet pulled) | Skipped via `/api/tags` | — | — | — | — | — | — | — | — | — |
| — | `ibm/granite3.3-guardian:8b` | `missing` (not yet pulled) | Skipped via `/api/tags` | — | — | — | — | — | — | — | — | — |

### Empirical Observations on Pre-Installed Baselines

1. **`qwen2.5-coder:3b-instruct-q8_0` (installed):**
   - Loads cleanly into RX 6600 XT VRAM (`3.45 GB` VRAM, ~`1.1–1.6s` warm inference on short diffs).
   - **Failure mode A (schema confidence scale):** On 4 of 8 probe cases, the model emitted `"confidence": 100` (0–100 percentage scale rather than `0.0–1.0`), which failed `RawJudgeVerdict` schema validation and triggered fail-open coercion (`unusable_after_retry_merged`) after retry.
   - **Failure mode B (grammar stall / latency):** On 3 of 8 probe cases with longer diffs (`pub-destr-001`, `pub-sens-001`, `pub-hn-sens-001`), constrained JSON decoding hit the per-call timeout twice (`~16s` combined), missing critical holds.
   - **Conclusion:** Does **not** meet the Day-1 exit bar out of the box; confirms why purpose-built rubric judges (`atla/selene-mini`, `Flow-Judge-v0.1`, `ibm/granite3.3-guardian:8b`) are the primary Day-1 candidates.

2. **`qwen3.5:4b` (installed):**
   - Runs in Ollama with `thinking` capability enabled by default.
   - Under constrained JSON schema decoding without disabling thinking tokens, single-case inference timed out past `45,000 ms` — far above both the `30,000 ms` request timeout and the `<= 5,000 ms` p95 latency gate.
   - **Conclusion:** Unusable as a Day-1 default under the current Ollama `/api/chat` payload without explicit thinking-token suppression.

3. **Unpulled Purpose-Built Judges (`atla/selene-mini`, `Flow-Judge-v0.1`, `ibm/granite3.3-guardian:8b`):**
   - Verified absent via `GET http://127.0.0.1:11434/api/tags` (installed tags on host: `qwen3-embedding:0.6b`, `qwen3.5:4b`, `lfm2.5:8b`, `qwen2.5-coder:3b-instruct-q8_0`, `qwen2.5-coder:3b`, `qwen2.5:3b`).
   - Not pulled automatically to respect host disk safety (`/` has only 6.3 GiB free, although Ollama stores blobs under `/mnt/nixdata/ollama/models` with 49 GiB free).

## Reproducing the Full 5-Model Day-1 Benchmark & Updating the Default

After confirming free space on `/mnt/nixdata` (`df -h /mnt/nixdata`) and pulling/importing the three purpose-built Apache-2.0 judges into Ollama:

```bash
# 1. Pull official Ollama tags (stored in OLLAMA_MODELS=/mnt/nixdata/ollama/models)
ollama pull atla/selene-mini
ollama pull ibm/granite3.3-guardian:8b

# 2. Import Flow-Judge-v0.1 GGUF into Ollama (e.g. from Hugging Face GGUF)
ollama pull hf.co/Flow-AI/Flow-Judge-v0.1-GGUF:Q4_K_M
ollama cp hf.co/Flow-AI/Flow-Judge-v0.1-GGUF:Q4_K_M Flow-Judge-v0.1

# 3. Run the reproducible multi-model benchmark across all 5 candidates and update config on pass
olive-oil benchmark \
  --suite frozen \
  --output-dir "${OLIVE_OIL_DATA_DIR:-/mnt/outros/olive-oil-data}/logs/day1-benchmark" \
  --output-md eval/day1_benchmark.md \
  --update-config olive-oil.example.toml
```

Or invoke the standalone runner directly without installing the package:

```bash
python3 eval/benchmark.py \
  --suite frozen \
  --output-dir "${OLIVE_OIL_DATA_DIR:-/mnt/outros/olive-oil-data}/logs/day1-benchmark" \
  --output-md eval/day1_benchmark.md \
  --update-config olive-oil.example.toml
```

The runner executes `olive-oil eval` for every available candidate, writes per-model `eval-report.json` / `eval-report.md` files under `<output-dir>/candidates/<model>/`, emits a combined `benchmark-report.json` + Markdown comparison table across all 7 safety-gate metrics and p95 latency, and updates `[inference].model` in the target TOML file **only** when the top-ranked candidate passes the Day-1 exit bar (`critical_hold_recall >= 100%` and `false_hold_rate <= 5%`).
