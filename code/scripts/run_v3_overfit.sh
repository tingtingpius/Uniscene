#!/usr/bin/env bash
set -euo pipefail
V3_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${V3_PROJECT_DIR}"
export UNI3R_ROOT="${V3_PROJECT_DIR}" ASG_ROOT="${V3_PROJECT_DIR}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
V3_OVERFIT_DIR="${V3_OVERFIT_DIR:-./runs/overfit-scene0000-8trios}"
mkdir -p "${V3_OVERFIT_DIR}"
exec bash scripts/train_v3.sh \
  --split-file configs/scannet_5split.json \
  --overfit-scene scene0000_00 --overfit-samples 8 \
  --output-dir "${V3_OVERFIT_DIR}" \
  --max-steps 2000 --epochs 10000 --batch-size 1 --workers 0 \
  --wan-lr 0.00002 --v3-lr 0.0001 --aux-warmup-steps 100 \
  --save-every 500 --eval-every 100 --log-every 10 \
  --val-inference-steps 20 "$@"
