#!/usr/bin/env bash
set -euo pipefail
V3_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${V3_PROJECT_DIR}"
export UNI3R_ROOT="${V3_PROJECT_DIR}" ASG_ROOT="${V3_PROJECT_DIR}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
V3_DIR="${V3_DIR:-./runs/v3_5scene_400k}"
mkdir -p "${V3_DIR}"
# Overfit five scenes; checkpoint every 5000, full evaluation every 10000.
# Pointcloud is evaluated manually at the end rather than at every checkpoint.
exec bash scripts/train_v3.sh \
  --split-file configs/scannet_5split_overfit.json \
  --output-dir "${V3_DIR}" \
  --max-steps 400000 --epochs 100000 --batch-size 1 --workers 4 \
  --wan-lr 0.00002 --v3-lr 0.0001 --aux-warmup-steps 1000 \
  --save-every 5000 --eval-every 10000 --log-every 20 \
  --val-samples 40 --val-inference-steps 20 \
  --early-stop-patience 1000 --no-val-pointcloud "$@"
