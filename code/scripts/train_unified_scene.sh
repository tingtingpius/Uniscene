#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29527}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,4,5,6}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
IFS=',' read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
initialization=(--init-checkpoint checkpoints/unified_scene_phase1_ddp/checkpoint-last.pt)
for arg in "$@"; do
  case "$arg" in
    --resume|--resume=*|--init-checkpoint|--init-checkpoint=*) initialization=();;
  esac
done

NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}" \
GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}" \
"${TORCHRUN_BIN:-$(command -v torchrun)}" \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node="${#GPUS[@]}" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  scripts/train_unified_scene.py "${initialization[@]}" "$@"
