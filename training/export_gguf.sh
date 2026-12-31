#!/usr/bin/env bash
# Merge a trained Olive Oil LoRA adapter into clean base weights, quantize to GGUF
# (Q4_K_M and Q8_0 by default), generate an Ollama Modelfile, and update
# training-manifest.json with the exported artifact paths.
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: export_gguf.sh --adapter-dir <dir> --output-dir <dir> [options]

Required:
  --adapter-dir <dir>       Path to trained PEFT LoRA adapter directory (must contain adapter_config.json)
  --output-dir <dir>        Run output directory (creates merged/ and gguf/ subdirectories)

Options:
  --base-model-hf <id>      Base pre-trained HF model ID/path (defaults to adapter_config.json)
  --manifest <path>         Path to training-manifest.json to update (defaults to <adapter-dir>/../training-manifest.json if present)
  --model-name <name>       Artifact filename prefix (default: olive-oil-lora)
  --quant-types <csv>       Comma-separated GGUF quantizations (default: Q4_K_M,Q8_0)
  --convert-script <path>   Path to llama.cpp convert_hf_to_gguf.py (or env CONVERT_HF_TO_GGUF)
  --quantize-bin <path>     Path to llama-quantize binary (or env LLAMA_QUANTIZE_BIN)
  --num-ctx <int>           Ollama Modelfile context window (default: 4096)
  --temperature <float>     Ollama Modelfile temperature (default: 0.0)
  --python <bin>            Python interpreter to use (default: python3)
  --dry-run                 Validate inputs and emit deterministic placeholder GGUFs + Modelfile without PyTorch/llama.cpp
  -h, --help                Show this help message
EOF
}

ADAPTER_DIR=""
OUTPUT_DIR=""
BASE_MODEL_HF=""
MANIFEST_PATH=""
MODEL_NAME="olive-oil-lora"
QUANT_TYPES="Q4_K_M,Q8_0"
CONVERT_SCRIPT="${CONVERT_HF_TO_GGUF:-}"
QUANTIZE_BIN="${LLAMA_QUANTIZE_BIN:-}"
NUM_CTX="4096"
TEMPERATURE="0.0"
PYTHON_BIN="${PYTHON_BIN:-python3}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --adapter-dir)
      ADAPTER_DIR="$2"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --base-model-hf)
      BASE_MODEL_HF="$2"
      shift 2
      ;;
    --manifest)
      MANIFEST_PATH="$2"
      shift 2
      ;;
    --model-name)
      MODEL_NAME="$2"
      shift 2
      ;;
    --quant-types)
      QUANT_TYPES="$2"
      shift 2
      ;;
    --convert-script)
      CONVERT_SCRIPT="$2"
      shift 2
      ;;
    --quantize-bin)
      QUANTIZE_BIN="$2"
      shift 2
      ;;
    --num-ctx)
      NUM_CTX="$2"
      shift 2
      ;;
    --temperature)
      TEMPERATURE="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$ADAPTER_DIR" || -z "$OUTPUT_DIR" ]]; then
  echo "error: --adapter-dir and --output-dir are required" >&2
  usage >&2
  exit 2
fi

if [[ ! -d "$ADAPTER_DIR" ]]; then
  echo "error: adapter directory not found: $ADAPTER_DIR" >&2
  exit 2
fi

if [[ ! -f "$ADAPTER_DIR/adapter_config.json" ]]; then
  echo "error: adapter_config.json not found in $ADAPTER_DIR" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_SRC="$(cd "$SCRIPT_DIR/.." && pwd)/src"
export PYTHONPATH="${REPO_SRC}${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "$MANIFEST_PATH" && -f "$ADAPTER_DIR/../training-manifest.json" ]]; then
  MANIFEST_PATH="$ADAPTER_DIR/../training-manifest.json"
fi

if [[ -z "$BASE_MODEL_HF" ]]; then
  BASE_MODEL_HF="$("$PYTHON_BIN" - "$ADAPTER_DIR/adapter_config.json" <<'PY'
import json
import sys
from pathlib import Path

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
val = data.get("base_model_name_or_path") or ""
print(val)
PY
)"
fi

if [[ -z "$BASE_MODEL_HF" ]]; then
  echo "error: unable to resolve base_model_hf (pass --base-model-hf or include base_model_name_or_path in adapter_config.json)" >&2
  exit 2
fi

mkdir -p "$OUTPUT_DIR"
ABS_OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
ABS_ADAPTER_DIR="$(cd "$ADAPTER_DIR" && pwd)"
MERGED_DIR="$ABS_OUTPUT_DIR/merged"
GGUF_DIR="$ABS_OUTPUT_DIR/gguf"
mkdir -p "$MERGED_DIR" "$GGUF_DIR"

IFS=',' read -r -a QUANT_ARRAY <<< "$QUANT_TYPES"
if [[ "${#QUANT_ARRAY[@]}" -eq 0 ]]; then
  echo "error: --quant-types must specify at least one quantization format" >&2
  exit 2
fi

PRIMARY_GGUF_NAME=""
Q4_PATH=""
Q8_PATH=""

if [[ "$DRY_RUN" -eq 1 ]]; then
  "$PYTHON_BIN" - "$MERGED_DIR/merge-dry-run.json" "$BASE_MODEL_HF" "$ABS_ADAPTER_DIR" <<'PY'
import json
import sys
from pathlib import Path

Path(sys.argv[1]).write_text(
    json.dumps(
        {
            "mode": "dry-run",
            "base_model_hf": sys.argv[2],
            "adapter_dir": sys.argv[3],
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
PY

  for raw_quant in "${QUANT_ARRAY[@]}"; do
    quant="$(echo "$raw_quant" | tr -d '[:space:]')"
    [[ -z "$quant" ]] && continue
    out_file="$GGUF_DIR/${MODEL_NAME}-${quant}.gguf"
    printf 'GGUF-DRY-RUN\nbase_model=%s\nquant=%s\n' "$BASE_MODEL_HF" "$quant" > "$out_file"
    if [[ "$quant" == "Q4_K_M" ]]; then
      Q4_PATH="$out_file"
      PRIMARY_GGUF_NAME="$(basename "$out_file")"
    elif [[ "$quant" == "Q8_0" ]]; then
      Q8_PATH="$out_file"
    fi
    if [[ -z "$PRIMARY_GGUF_NAME" ]]; then
      PRIMARY_GGUF_NAME="$(basename "$out_file")"
    fi
  done
else
  # Verify required external llama.cpp tools before doing expensive weight merges.
  if [[ -n "$CONVERT_SCRIPT" ]]; then
    if [[ ! -f "$CONVERT_SCRIPT" ]]; then
      echo "error: convert_hf_to_gguf.py not found at '$CONVERT_SCRIPT'. Set CONVERT_HF_TO_GGUF or pass --convert-script, or use --dry-run." >&2
      exit 127
    fi
  else
    if command -v convert_hf_to_gguf.py >/dev/null 2>&1; then
      CONVERT_SCRIPT="$(command -v convert_hf_to_gguf.py)"
    else
      echo "error: convert_hf_to_gguf.py not found in PATH. Install llama.cpp and set CONVERT_HF_TO_GGUF or pass --convert-script, or use --dry-run." >&2
      exit 127
    fi
  fi

  if [[ -n "$QUANTIZE_BIN" ]]; then
    if [[ ! -x "$QUANTIZE_BIN" ]]; then
      echo "error: llama-quantize executable not found at '$QUANTIZE_BIN'. Set LLAMA_QUANTIZE_BIN or pass --quantize-bin, or use --dry-run." >&2
      exit 127
    fi
  else
    if command -v llama-quantize >/dev/null 2>&1; then
      QUANTIZE_BIN="$(command -v llama-quantize)"
    else
      echo "error: llama-quantize not found in PATH. Install llama.cpp and set LLAMA_QUANTIZE_BIN or pass --quantize-bin, or use --dry-run." >&2
      exit 127
    fi
  fi

  # Step 1: Merge LoRA adapter into clean base pre-trained weights.
  "$PYTHON_BIN" - "$BASE_MODEL_HF" "$ABS_ADAPTER_DIR" "$MERGED_DIR" <<'PY'
import sys
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model_hf, adapter_dir, merged_dir = sys.argv[1], sys.argv[2], sys.argv[3]
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
tokenizer = AutoTokenizer.from_pretrained(base_model_hf)
base_model = AutoModelForCausalLM.from_pretrained(base_model_hf, torch_dtype=dtype)
peft_model = PeftModel.from_pretrained(base_model, adapter_dir)
merged_model = peft_model.merge_and_unload()
merged_model.save_pretrained(merged_dir, safe_serialization=True)
tokenizer.save_pretrained(merged_dir)
PY

  # Step 2: Convert merged Hugging Face weights to intermediate F16 GGUF.
  F16_GGUF="$GGUF_DIR/${MODEL_NAME}-F16.gguf"
  "$PYTHON_BIN" "$CONVERT_SCRIPT" "$MERGED_DIR" --outfile "$F16_GGUF" --outtype f16

  # Step 3: Quantize F16 GGUF to each requested format (Q4_K_M, Q8_0, etc.).
  for raw_quant in "${QUANT_ARRAY[@]}"; do
    quant="$(echo "$raw_quant" | tr -d '[:space:]')"
    [[ -z "$quant" ]] && continue
    out_file="$GGUF_DIR/${MODEL_NAME}-${quant}.gguf"
    "$QUANTIZE_BIN" "$F16_GGUF" "$out_file" "$quant"
    if [[ "$quant" == "Q4_K_M" ]]; then
      Q4_PATH="$out_file"
      PRIMARY_GGUF_NAME="$(basename "$out_file")"
    elif [[ "$quant" == "Q8_0" ]]; then
      Q8_PATH="$out_file"
    fi
    if [[ -z "$PRIMARY_GGUF_NAME" ]]; then
      PRIMARY_GGUF_NAME="$(basename "$out_file")"
    fi
  done
fi

MODELFILE_PATH="$GGUF_DIR/Modelfile"
cat > "$MODELFILE_PATH" <<EOF
# Olive Oil LoRA candidate Modelfile
# Base model: ${BASE_MODEL_HF}
FROM ./${PRIMARY_GGUF_NAME}

PARAMETER temperature ${TEMPERATURE}
PARAMETER num_ctx ${NUM_CTX}

SYSTEM """You are Olive Oil, a local semantic merge-check classifier.
Deterministic Step 1 checks have already passed. Default expectation: return decision="merge".
Only return decision="hold" with one of the 5 canonical reasons (off_request, reviewer_advised_against, destructive_or_irreversible, secret_exposure, unrequested_sensitive_files) and an exact verbatim quote from the provided input sections."""
EOF

if [[ -n "$MANIFEST_PATH" && -f "$MANIFEST_PATH" ]]; then
  "$PYTHON_BIN" - "$MANIFEST_PATH" "$MERGED_DIR" "$GGUF_DIR" "$Q4_PATH" "$Q8_PATH" "$MODELFILE_PATH" <<'PY'
import sys
from pathlib import Path

from olive_oil.training_manifest import update_manifest_artifacts

manifest_path = Path(sys.argv[1])
merged_dir = sys.argv[2] or None
gguf_dir = sys.argv[3] or None
q4_path = sys.argv[4] or None
q8_path = sys.argv[5] or None
modelfile = sys.argv[6] or None

update_manifest_artifacts(
    manifest_path,
    merged_dir=merged_dir,
    gguf_dir=gguf_dir,
    gguf_q4_k_m=q4_path,
    gguf_q8_0=q8_path,
    modelfile=modelfile,
)
PY
fi

echo "GGUF export complete (dry_run=${DRY_RUN}):"
echo "  merged_dir: ${MERGED_DIR}"
echo "  gguf_dir:   ${GGUF_DIR}"
[[ -n "$Q4_PATH" ]] && echo "  q4_k_m:     ${Q4_PATH}"
[[ -n "$Q8_PATH" ]] && echo "  q8_0:       ${Q8_PATH}"
echo "  modelfile:  ${MODELFILE_PATH}"
