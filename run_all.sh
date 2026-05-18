#!/usr/bin/env bash
# Run mem0/LOCOMO end-to-end over ALL conversations.
# Starts a single vLLM server, reuses it across all conversations, stops it at the end.
#
# Usage:
#   bash run_all.sh
#   N_CONVS=3 bash run_all.sh                # only the first 3 conversations
#   START_IDX=2 END_IDX=5 bash run_all.sh
#   KEEP_VLLM=1 bash run_all.sh              # leave vLLM running after the script exits
set -euo pipefail

DATASET="${DATASET:-dataset/locomo10.json}"
OUT_DIR="${OUT_DIR:-results}"
QDRANT_ROOT="${QDRANT_ROOT:-./qdrant_data}"
TOP_K="${TOP_K:-3}"
LOG_DIR="${LOG_DIR:-logs}"
START_IDX="${START_IDX:-0}"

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

# Auto-detect number of conversations if not specified
if [[ -z "${END_IDX:-}" && -z "${N_CONVS:-}" ]]; then
    DETECTED_N=$(python -c "import json; print(len(json.load(open('${DATASET}'))))")
    END_IDX=$((DETECTED_N - 1))
elif [[ -n "${N_CONVS:-}" && -z "${END_IDX:-}" ]]; then
    END_IDX=$((START_IDX + N_CONVS - 1))
fi

echo "Running conversations ${START_IDX}..${END_IDX}"

# shellcheck source=_vllm_lib.sh
source "$(dirname "$0")/_vllm_lib.sh"

cleanup() {
    if [[ "${KEEP_VLLM:-0}" != "1" ]]; then
        stop_vllm
    else
        echo "[vllm] KEEP_VLLM=1 set; leaving server running (PID=${VLLM_PID:-?})"
    fi
}
trap cleanup EXIT INT TERM

echo "================================================================"
echo "[vllm] start (will be reused across all conversations)"
echo "================================================================"
start_vllm

for (( i=START_IDX; i<=END_IDX; i++ )); do
    echo
    echo "################################################################"
    echo "# CONVERSATION ${i}: ADD memories"
    echo "################################################################"
    if ! python -m src.add_memories \
            --dataset "${DATASET}" \
            --conv_idx "${i}" \
            --out_dir "${OUT_DIR}" \
            --qdrant_root "${QDRANT_ROOT}" \
            2>&1 | tee "${LOG_DIR}/add_conv${i}.log"; then
        echo "[conv ${i}] ADD failed. Continuing." | tee -a "${LOG_DIR}/run_all_errors.log"
        continue
    fi

    echo
    echo "################################################################"
    echo "# CONVERSATION ${i}: SEARCH + ANSWER"
    echo "################################################################"
    if ! python -m src.search_answer \
            --dataset "${DATASET}" \
            --conv_idx "${i}" \
            --out_dir "${OUT_DIR}" \
            --top_k "${TOP_K}" \
            --qdrant_root "${QDRANT_ROOT}" \
            2>&1 | tee "${LOG_DIR}/search_conv${i}.log"; then
        echo "[conv ${i}] SEARCH failed. Continuing." | tee -a "${LOG_DIR}/run_all_errors.log"
        continue
    fi

    echo
    echo "################################################################"
    echo "# CONVERSATION ${i}: EVAL (F1 + BLEU-1)"
    echo "################################################################"
    python -m src.evaluate \
        --input "${OUT_DIR}/results_conv${i}.json" \
        --output "${OUT_DIR}/eval_conv${i}.json" \
        2>&1 | tee "${LOG_DIR}/eval_conv${i}.log" || true
done

echo
echo "################################################################"
echo "# AGGREGATE across all conversations"
echo "################################################################"
python -m src.evaluate \
    --input_dir "${OUT_DIR}" \
    --output "${OUT_DIR}/eval_all.json" \
    2>&1 | tee "${LOG_DIR}/eval_all.log"

echo
echo "Final scores -> ${OUT_DIR}/eval_all.json"