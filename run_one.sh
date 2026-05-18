#!/usr/bin/env bash
# Run mem0/LOCOMO end-to-end for a single conversation index.
# Starts vLLM in the background, runs the workload, then stops vLLM.
#
# Usage:
#   bash run_one.sh <conv_idx>
#   bash run_one.sh 0
#
# Override anything via env vars:
#   MODEL=Qwen/Qwen2.5-3B-Instruct PORT=8000 MAX_MODEL_LEN=16384 bash run_one.sh 0
#   KEEP_VLLM=1 bash run_one.sh 0     # leave vLLM running after the script exits
set -euo pipefail

CONV_IDX="${1:?usage: bash run_one.sh <conv_idx>}"
DATASET="${DATASET:-dataset/locomo10.json}"
OUT_DIR="${OUT_DIR:-results}"
QDRANT_ROOT="${QDRANT_ROOT:-./qdrant_data}"
TOP_K="${TOP_K:-30}"
LOG_DIR="${LOG_DIR:-logs}"

# vLLM-server config
export MODEL="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen2.5-3b-instruct}"
export PORT="${PORT:-8000}"
export HOST="${HOST:-0.0.0.0}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
export GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.85}"
export DTYPE="${DTYPE:-bfloat16}"
export VLLM_LOG="${VLLM_LOG:-${LOG_DIR}/vllm.log}"

# Client-side config consumed by src/utils.py
export VLLM_BASE_URL="${VLLM_BASE_URL:-http://localhost:${PORT}/v1}"
export VLLM_API_KEY="${VLLM_API_KEY:-EMPTY}"
export VLLM_MODEL_NAME="${VLLM_MODEL_NAME:-${SERVED_MODEL_NAME}}"
export EMBED_MODEL="${EMBED_MODEL:-BAAI/bge-small-en-v1.5}"
export EMBED_DIMS="${EMBED_DIMS:-384}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}" "${QDRANT_ROOT}"

# shellcheck source=_vllm_lib.sh
source "$(dirname "$0")/_vllm_lib.sh"

# Make sure vLLM is torn down on any exit (success, error, Ctrl-C),
# unless the user explicitly asked to keep it.
cleanup() {
    if [[ "${KEEP_VLLM:-0}" != "1" ]]; then
        stop_vllm
    else
        echo "[vllm] KEEP_VLLM=1 set; leaving server running (PID=${VLLM_PID:-?})"
    fi
}
trap cleanup EXIT INT TERM

echo "================================================================"
echo "[vllm] start"
echo "================================================================"
start_vllm

echo "================================================================"
echo "[conv ${CONV_IDX}] ADD memories"
echo "================================================================"
python -m src.add_memories \
    --dataset "${DATASET}" \
    --conv_idx "${CONV_IDX}" \
    --out_dir "${OUT_DIR}" \
    --qdrant_root "${QDRANT_ROOT}" \
    2>&1 | tee "${LOG_DIR}/add_conv${CONV_IDX}.log"

echo "================================================================"
echo "[conv ${CONV_IDX}] SEARCH + ANSWER"
echo "================================================================"
python -m src.search_answer \
    --dataset "${DATASET}" \
    --conv_idx "${CONV_IDX}" \
    --out_dir "${OUT_DIR}" \
    --top_k "${TOP_K}" \
    --qdrant_root "${QDRANT_ROOT}" \
    2>&1 | tee "${LOG_DIR}/search_conv${CONV_IDX}.log"

echo "================================================================"
echo "[conv ${CONV_IDX}] EVAL (F1 + BLEU-1)"
echo "================================================================"
python -m src.evaluate \
    --input "${OUT_DIR}/results_conv${CONV_IDX}.json" \
    --output "${OUT_DIR}/eval_conv${CONV_IDX}.json" \
    2>&1 | tee "${LOG_DIR}/eval_conv${CONV_IDX}.log"

echo "[conv ${CONV_IDX}] done."