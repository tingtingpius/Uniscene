#!/usr/bin/env bash
set -euo pipefail
exec bash scripts/train_asg_v2.sh \
  --wan-size 14B \
  --wan-ckpt checkpoints/wan/Wan2.1-T2V-14B \
  --vae-ckpt checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth \
  --data-root data/scannet/scans \
  --split-file configs/scannet_full_split.json \
  --index-dir cache/sens_index \
  --encoder-ckpt checkpoints/pretrained_models/arbitrary_views.pth \
  --lseg-ckpt checkpoints/pretrained_models/demo_e200.ckpt \
  --output-dir checkpoints/asg_v2_wan14b \
  --batch-size 1 \
  --workers 2 \
  --lr 1e-4 \
  --wan-lr 5e-5 \
  --lora-rank 32 \
  --lora-alpha 64 \
  "$@"
