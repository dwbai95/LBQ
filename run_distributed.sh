#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 CONFIG [GPU_IDS] [extra main.py arguments...]" >&2
  echo "Example: $0 configs/imagenet1k_resnet34.yaml 0,1,2,3,4,5,6,7" >&2
  exit 2
fi

config=$1
shift
gpu_ids=${1:-${CUDA_VISIBLE_DEVICES:-}}
if [[ $# -gt 0 ]]; then
  shift
fi

if [[ -z "$gpu_ids" ]]; then
  echo "GPU_IDS or CUDA_VISIBLE_DEVICES must be set." >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES=$gpu_ids
IFS=',' read -r -a gpu_array <<< "$gpu_ids"
nproc=${#gpu_array[@]}
master_addr=${MASTER_ADDR:-127.0.0.1}
master_port=${MASTER_PORT:-29500}

exec torchrun \
  --nproc-per-node="$nproc" \
  --master-addr="$master_addr" \
  --master-port="$master_port" \
  main.py --config "$config" "$@"
