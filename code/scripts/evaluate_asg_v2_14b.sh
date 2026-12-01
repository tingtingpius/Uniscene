#!/usr/bin/env bash
set -euo pipefail
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
fi
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 30000))}"
exec "$PYTHON_BIN" -m torch.distributed.run \
  --nproc_per_node="${#GPUS[@]}" --master_addr=127.0.0.1 \
  --master_port="$MASTER_PORT" scripts/evaluate_asg_v2.py "$@"
