#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd -P)
LORA_RANK=${LORA_RANK:-16}
LORA_ALPHA=${LORA_ALPHA:-32}
if [[ ! $LORA_RANK =~ ^[1-9][0-9]*$ || ! $LORA_ALPHA =~ ^[1-9][0-9]*$ ]]; then
  echo "LORA_RANK and LORA_ALPHA must be positive integers" >&2
  exit 1
fi

# Qwen3.5 language layers include both softmax attention and Gated DeltaNet.
targets='.*language_model\.layers\..*\.(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)'
export LR=${LR:-1e-4}
export GPUS=${GPUS:-2}
export BATCH_SIZE=${BATCH_SIZE:-4}

exec bash "$SCRIPT_DIR/train_qwen3_5_2b.sh" \
  optim.lr_warmup_steps_ratio=0.03 "$@" \
  model.lora_rank="$LORA_RANK" model.lora_alpha="$LORA_ALPHA" \
  "model.target_modules='$targets'" \
  'checkpoint.save_contents=[model,optimizer,extra]'
