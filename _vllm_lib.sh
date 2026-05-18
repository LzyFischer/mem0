#!/usr/bin/env bash
# Helper functions for managing a background vLLM server.
# Source this from other bash scripts:  source ./_vllm_lib.sh
#
# Exports / honors these env vars:
#   MODEL              (default: Qwen/Qwen2.5-3B-Instruct)
#   SERVED_MODEL_NAME  (default: qwen2.5-3b-instruct) -- what clients pass as `model=`
#   PORT               (default: 8000)
#   HOST               (default: 0.0.0.0)
#   MAX_MODEL_LEN      (default: 16384)
#   GPU_MEM_UTIL       (default: 0.85)
#   DTYPE              (default: bfloat16)
#   VLLM_API_KEY       (default: EMPTY) -- shared between server (--api-key) and client (Authorization)
#   VLLM_STARTUP_TIMEOUT  (default: 600 seconds)
#   VLLM_LOG           (default: logs/vllm.log)

start_vllm() {
    local model="${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
    local served_name="${SERVED_MODEL_NAME:-qwen2.5-3b-instruct}"
    local host="${HOST:-0.0.0.0}"
    local port="${PORT:-8000}"
    local max_len="${MAX_MODEL_LEN:-16384}"
    local gpu_util="${GPU_MEM_UTIL:-0.85}"
    local dtype="${DTYPE:-bfloat16}"
    local log_path="${VLLM_LOG:-logs/vllm.log}"
    local timeout="${VLLM_STARTUP_TIMEOUT:-600}"
    local api_key="${VLLM_API_KEY:-EMPTY}"

    mkdir -p "$(dirname "${log_path}")"

    # If an existing server is already up on the same port, just reuse it.
    if curl -sf -H "Authorization: Bearer ${api_key}" \
            "http://localhost:${port}/v1/models" >/dev/null 2>&1; then
        echo "[vllm] reusing existing server on port ${port}"
        VLLM_PID=""
        return 0
    fi

    echo "[vllm] launching: model=${model} port=${port} max_model_len=${max_len}"
    echo "[vllm] logs -> ${log_path}"

    # shellcheck disable=SC2086
    nohup vllm serve "${model}" \
        --host "${host}" \
        --port "${port}" \
        --dtype "${dtype}" \
        --max-model-len "${max_len}" \
        --gpu-memory-utilization "${gpu_util}" \
        --served-model-name "${served_name}" \
        --api-key "${api_key}" \
        --enable-auto-tool-choice \
        --tool-call-parser hermes \
        > "${log_path}" 2>&1 &
    VLLM_PID=$!
    echo "[vllm] PID=${VLLM_PID}; waiting up to ${timeout}s for /v1/models ..."

    local waited=0
    while (( waited < timeout )); do
        if curl -sf -H "Authorization: Bearer ${api_key}" \
                "http://localhost:${port}/v1/models" >/dev/null 2>&1; then
            echo "[vllm] ready after ${waited}s"
            return 0
        fi
        # Bail early if the process died
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            echo "[vllm] ERROR: server process exited. Last 40 log lines:"
            tail -n 40 "${log_path}" >&2 || true
            return 1
        fi
        sleep 3
        waited=$((waited + 3))
    done

    echo "[vllm] ERROR: timeout waiting for server. Last 40 log lines:"
    tail -n 40 "${log_path}" >&2 || true
    return 1
}

stop_vllm() {
    if [[ -n "${VLLM_PID:-}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "[vllm] stopping PID=${VLLM_PID}"
        kill "${VLLM_PID}" 2>/dev/null || true
        for _ in 1 2 3 4 5; do
            kill -0 "${VLLM_PID}" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "${VLLM_PID}" 2>/dev/null; then
            kill -9 "${VLLM_PID}" 2>/dev/null || true
        fi
    fi
}