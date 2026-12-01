#!/usr/bin/env bash
set -euo pipefail

GPUS=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NPROC=$(awk -F, '{print NF}' <<<"$GPUS")
PYTHON=${UNI3R_PYTHON:-$(command -v python)}
export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MASTER_PORT=${MASTER_PORT:-29538}
"$PYTHON" -m torch.distributed.run --nnodes=1 --node_rank=0 \
  --master_addr=127.0.0.1 --master_port="$MASTER_PORT" \
  --nproc_per_node="$NPROC" \
  scripts/evaluate_asg_wan.py "$@"
