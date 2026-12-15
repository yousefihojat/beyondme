#!/usr/bin/env bash
# Phase 8b: train the LoRA, fuse it, import base and fused model into Ollama, and measure both.
# Run from the repository root, after make_dataset.py. Steps can be run one by one:
#   experiments/lora/run_experiment.sh train|fuse|import|measure|all
# Everything stays on this computer; the big files live in ~/BeyondMeData/lora.
set -euo pipefail

WORK="$HOME/BeyondMeData/lora"
BASE="$WORK/base-e4b-4bit"
FUSED="$WORK/fused-e4b-4bit"
BASE_TEXT="$WORK/base-text-e4b-4bit"  # the base saved like the fused model (text only)
ADAPTERS="$WORK/adapters"
HERE="$(cd "$(dirname "$0")" && pwd)"
BASE_NAME="beyondme-e4b-base"
LORA_NAME="beyondme-e4b-lora"

unload_models() {
  # Training needs the memory the chat model holds in Ollama.
  for model in $(curl -s localhost:11434/api/ps | python3 -c "import json,sys; print(' '.join(m['name'] for m in json.load(sys.stdin)['models']))"); do
    curl -s localhost:11434/api/generate -d "{\"model\": \"$model\", \"keep_alive\": 0}" > /dev/null
    echo "unloaded $model"
  done
}

train() {
  unload_models
  local examples iters
  examples=$(wc -l < "$WORK/data/train.jsonl")
  iters=$((examples * 2))  # two passes, batch size 1
  echo "training on $examples examples, $iters iterations"
  # Smaller GPU work packages and no compiled (fused) training step: with the defaults macOS
  # stopped the training on the M2 Pro ("Impacting Interactivity"), because one piece of GPU
  # work kept the screen waiting too long.
  MLX_DISABLE_COMPILE="${MLX_DISABLE_COMPILE:-1}" \
  MLX_MAX_OPS_PER_BUFFER="${MLX_MAX_OPS_PER_BUFFER:-4}" MLX_MAX_MB_PER_BUFFER="${MLX_MAX_MB_PER_BUFFER:-100}" \
  uv run --group lora python "$HERE/train.py" -c "$HERE/lora_config.yaml" --iters "$iters" \
    --model "$BASE" --data "$WORK/data" --adapter-path "$ADAPTERS" 2>&1 | tee "$WORK/train.log"
}

fuse() {
  # CHECKPOINT=100 uses the adapter saved after 100 steps (chosen by the validation loss);
  # without it the final adapter is used.
  local adapters="$ADAPTERS"
  if [ -n "${CHECKPOINT:-}" ]; then
    adapters="$WORK/adapters-step-$CHECKPOINT"
    rm -rf "$adapters" && mkdir -p "$adapters"
    cp "$ADAPTERS/adapter_config.json" "$adapters/"
    cp "$ADAPTERS/$(printf '%07d' "$CHECKPOINT")_adapters.safetensors" "$adapters/adapters.safetensors"
  fi
  rm -rf "$FUSED"
  uv run --group lora mlx_lm.fuse --model "$BASE" --adapter-path "$adapters" --save-path "$FUSED"
  # mlx-lm writes the template it loaded; keep the canonical one Ollama's renderer matches.
  cp "$BASE/chat_template.jinja" "$FUSED/chat_template.jinja"
  rm -rf "$BASE_TEXT"
  uv run --group lora python "$HERE/save_text_model.py" "$BASE" "$BASE_TEXT"
  cp "$BASE/chat_template.jinja" "$BASE_TEXT/chat_template.jinja"
  # Fit the text-only models to what Ollama's MLX runner expects (see the script).
  uv run --group lora python "$HERE/prepare_for_ollama.py" "$FUSED"
  uv run --group lora python "$HERE/prepare_for_ollama.py" "$BASE_TEXT"
}

import_one() {  # name folder
  local file
  file=$(mktemp)
  # Same renderer, parser and sampling settings as the official gemma4 models in Ollama.
  cat > "$file" <<EOF
FROM $2
RENDERER gemma4
PARSER gemma4
PARAMETER temperature 1
PARAMETER top_k 64
PARAMETER top_p 0.95
EOF
  ollama create "$1" -f "$file"
  rm -f "$file"
}

import_models() {
  # The fused copy is removed after import (Ollama keeps its own), to save disk.
  import_one "$LORA_NAME" "$FUSED" && rm -rf "$FUSED"
  import_one "$BASE_NAME" "$BASE_TEXT" && rm -rf "$BASE_TEXT"
  ollama list | grep beyondme-e4b
}

measure() {
  # The model manager's audition: 36 benchmark questions and 22 document questions per model.
  uv run beyondme models try "$BASE_NAME" "$LORA_NAME" --no-baseline --keep --yes 2>&1 | tee "$WORK/measure.log"
}

case "${1:-all}" in
  train) train ;;
  fuse) fuse ;;
  import) import_models ;;
  measure) measure ;;
  all) train; fuse; import_models; measure ;;
  *) echo "usage: $0 train|fuse|import|measure|all" >&2; exit 2 ;;
esac
