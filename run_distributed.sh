#!/bin/bash

# Distributed training launcher for LBQ SNN experiments.
# Usage: ./run_distributed.sh [number_of_gpus] [main.py args...]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NUM_GPUS_FROM_ARG=""
if [[ $# -gt 0 && "$1" =~ ^[0-9]+$ ]]; then
    NUM_GPUS_FROM_ARG="$1"
    shift
fi
ARGS=("$@")

detect_master_addr() {
    ip -o -4 addr show scope global 2>/dev/null \
        | awk '{split($4, a, "/"); if (a[1] != "127.0.0.1") {print a[1]; exit}}'
}

find_arg_value() {
    local name="$1"
    shift
    local previous=""
    for arg in "$@"; do
        if [[ "$previous" == "$name" ]]; then
            printf '%s\n' "$arg"
            return 0
        fi
        if [[ "$arg" == "$name="* ]]; then
            printf '%s\n' "${arg#*=}"
            return 0
        fi
        previous="$arg"
    done
}

resolve_config_path() {
    local path="$1"
    if [[ -z "$path" ]]; then
        return 0
    fi
    if [[ "$path" = /* ]]; then
        printf '%s\n' "$path"
    elif [[ -f "$path" ]]; then
        printf '%s\n' "$path"
    elif [[ -f "$SCRIPT_DIR/$path" ]]; then
        printf '%s\n' "$SCRIPT_DIR/$path"
    else
        printf '%s\n' "$path"
    fi
}

read_config_value() {
    local key="$1"
    local file="$2"
    if [[ -z "$file" || ! -f "$file" ]]; then
        return 0
    fi
    awk -v key="$key" '
        /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
        {
            line = $0
            sub(/[[:space:]]+#.*$/, "", line)
            if (line ~ "^[[:space:]]*" key "[[:space:]]*:") {
                sub("^[[:space:]]*" key "[[:space:]]*:[[:space:]]*", "", line)
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
                gsub(/^["'\''"]|["'\''"]$/, "", line)
                print line
            }
        }
    ' "$file" | tail -n 1
}

count_csv_items() {
    local value="${1// /}"
    if [[ -z "$value" ]]; then
        printf '0\n'
        return 0
    fi
    awk -F',' '{count=0; for (i=1; i<=NF; i++) if ($i != "") count++; print count}' <<< "$value"
}

CONFIG_ARG="$(find_arg_value "--config" "${ARGS[@]}")"
CONFIG_PATH="$(resolve_config_path "$CONFIG_ARG")"
CLI_GPU_IDS="$(find_arg_value "--gpu_ids" "${ARGS[@]}")"
if [[ -z "$CLI_GPU_IDS" ]]; then
    CLI_GPU_IDS="$(find_arg_value "--gpu-ids" "${ARGS[@]}")"
fi
CONFIG_GPU_IDS="$(read_config_value "gpu_ids" "$CONFIG_PATH")"
REQUESTED_GPU_IDS="${CLI_GPU_IDS:-$CONFIG_GPU_IDS}"

if [[ -n "$REQUESTED_GPU_IDS" ]]; then
    export CUDA_VISIBLE_DEVICES="$REQUESTED_GPU_IDS"
fi

if [[ -n "$NUM_GPUS_FROM_ARG" ]]; then
    NUM_GPUS="$NUM_GPUS_FROM_ARG"
else
    VISIBLE_FOR_COUNT="${REQUESTED_GPU_IDS:-${CUDA_VISIBLE_DEVICES:-}}"
    VISIBLE_COUNT="$(count_csv_items "$VISIBLE_FOR_COUNT")"
    if [[ "$VISIBLE_COUNT" -gt 0 ]]; then
        NUM_GPUS="$VISIBLE_COUNT"
    else
        NUM_GPUS="${NUM_GPUS:-5}"
    fi
fi

if [[ "$NUM_GPUS" -lt 1 ]]; then
    echo "[ERROR] Number of GPUs must be >= 1, got $NUM_GPUS" >&2
    exit 1
fi

if [[ -n "$REQUESTED_GPU_IDS" && -n "$NUM_GPUS_FROM_ARG" ]]; then
    REQUESTED_GPU_COUNT="$(count_csv_items "$REQUESTED_GPU_IDS")"
    if [[ "$REQUESTED_GPU_COUNT" -gt 0 && "$REQUESTED_GPU_COUNT" -ne "$NUM_GPUS" ]]; then
        echo "[ERROR] number_of_gpus ($NUM_GPUS) does not match gpu_ids ($REQUESTED_GPU_IDS => $REQUESTED_GPU_COUNT GPUs)." >&2
        echo "        Either remove the leading GPU count or make it match the config." >&2
        exit 1
    fi
fi

# Set distributed training environment variables
export MASTER_ADDR="${MASTER_ADDR:-$(detect_master_addr)}"
if [[ -z "${MASTER_ADDR}" ]]; then
    MASTER_ADDR="$(hostname -I 2>/dev/null | awk '{print $1}')"
    export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
fi
export MASTER_PORT="${MASTER_PORT:-29500}"
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-NVL}"

# Optional: Set OMP threads to avoid CPU oversubscription
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

echo "=========================================="
echo "Starting Distributed Training"
echo "=========================================="
echo "Number of GPUs: $NUM_GPUS"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<all>}"
echo "Master Address: $MASTER_ADDR:$MASTER_PORT"
echo "NCCL P2P Level: $NCCL_P2P_LEVEL"
echo "=========================================="

# Launch training with torchrun
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    main.py --distributed True "${ARGS[@]}"

echo "=========================================="
echo "Training Complete"
echo "=========================================="
