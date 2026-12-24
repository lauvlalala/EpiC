#!/usr/bin/env bash
# Unified multi-GPU data-parallel launcher for math evaluation.
#
# Usage:
#   bash scripts/eval.sh <model> <mode: nt|t|instruct> <output_dir> [lora_path] [num_gpus] [benchmarks]
#
# Example:
#   bash scripts/eval.sh Qwen/Qwen3-4B nt eval_outputs/qwen3-4b-t2nt outputs/qwen3-4b-t2nt 8
set -euo pipefail

MODEL="${1:?Usage: bash scripts/eval.sh <model> <nt|t|instruct> <output_dir> [lora_path] [num_gpus] [benchmarks]}"
MODE="${2:?Specify mode: nt | t | instruct}"
OUTPUT_DIR="${3:?Specify output directory}"
LORA_PATH="${4:-}"
NUM_GPUS="${5:-8}"
BENCHMARKS="${6:-aime24,aime25,hmmt25,amc23,aime26}"

mkdir -p "${OUTPUT_DIR}"
PIDS=()
for (( r=0; r<NUM_GPUS; r++ )); do
  CUDA_VISIBLE_DEVICES="${r}" python -m eval.eval_math \
    --model "${MODEL}" \
    --lora "${LORA_PATH}" \
    --mode "${MODE}" \
    --benchmarks "${BENCHMARKS}" \
    --output_dir "${OUTPUT_DIR}" \
    --rank "${r}" \
    --world_size "${NUM_GPUS}" \
    > "${OUTPUT_DIR}/rank${r}.log" 2>&1 &
  PIDS+=($!)
done

for pid in "${PIDS[@]}"; do
  wait "${pid}"
done

python -m eval.eval_math --summarize_dir "${OUTPUT_DIR}"
