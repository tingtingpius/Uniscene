#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-$(command -v python)}"
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "Set CUDA_VISIBLE_DEVICES, for example 4,5,6,7" >&2
  exit 2
fi
IFS=',' read -ra ASG_GPUS <<< "${CUDA_VISIBLE_DEVICES}"
NPROC="${#ASG_GPUS[@]}"
MASTER_PORT="${MASTER_PORT:-$((20000 + RANDOM % 30000))}"

exec "${PYTHON_BIN}" -m torch.distributed.run \
  --nproc_per_node="${NPROC}" \
  --master_addr=127.0.0.1 \
  --master_port="${MASTER_PORT}" \
  scripts/train_asg_v2.py "$@"
