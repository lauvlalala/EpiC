#!/usr/bin/env bash
# Unified launcher for EpiC training across all four self-distillation settings.
#
# Usage:
#   bash scripts/train.sh <setting> [model] [output_dir] [num_gpus]
#
# Settings: t2nt | nt2nt | t2t | instruct
# Example:
#   bash scripts/train.sh t2nt Qwen/Qwen3-4B outputs/qwen3-4b-t2nt 8
set -euo pipefail

SETTING="${1:?Usage: bash scripts/train.sh <t2nt|nt2nt|t2t|instruct> [model] [output_dir] [num_gpus]}"
MODEL="${2:-Qwen/Qwen3-4B}"
OUTPUT_DIR="${3:-outputs/epic_${SETTING}}"
NUM_GPUS="${4:-8}"

PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
# Keep effective batch size = 32 (4 * 1 * 8 = 32 on 8 GPUs; 4 * 2 * 4 = 32 on 4 GPUs)
GRAD_ACCUM="${GRAD_ACCUM:-$(( 32 / (PER_DEVICE_BS * NUM_GPUS) ))}"
if (( GRAD_ACCUM < 1 )); then
  GRAD_ACCUM=1
fi

accelerate launch \
  --config_file accelerate.yaml \
  --num_processes "${NUM_GPUS}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  train_epic.py \
  --model "${MODEL}" \
  --setting "${SETTING}" \
  --output_dir "${OUTPUT_DIR}" \
  --per_device_batch_size "${PER_DEVICE_BS}" \
  --grad_accum "${GRAD_ACCUM}" \
  --alpha "${ALPHA:-2.0}" \
  --tau "${TAU:-0.01}" \
  --clip_m "${CLIP_M:-3.0}" \
  --max_steps "${MAX_STEPS:-300}" \
  --lr "${LR:-5e-6}" \
  --seed "${SEED:-42}"
