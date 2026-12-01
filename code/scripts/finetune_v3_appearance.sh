#!/usr/bin/env bash
set -eo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
arm="${1:-}"
case "$arm" in
  lr) perceptual_weight=0; max_steps=2000 ;;
  lpips) perceptual_weight=0.1; max_steps=400000 ;;
  *) echo 'Usage: bash scripts/finetune_v3_appearance.sh {lr|lpips} [--dry-run]'; exit 2 ;;
esac
shift
dry_run=0
if [[ "${1:-}" == '--dry-run' ]]; then dry_run=1; shift; fi
if (( $# )); then echo 'Unexpected arguments; edit the explicit experiment settings in this script.' >&2; exit 2; fi
set -u
cd "$project_root"
export UNI3R_ROOT="$project_root" ASG_ROOT="$project_root"
export CUDA_VISIBLE_DEVICES=4,5,6,7
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
run_dir="./runs/v3_appearance_${arm}"
log_path="$project_root/logs/v3_appearance_${arm}.log"
checkpoint="./ccfa-workfiles/experiments/appearance-recovery/input/v3-best-appearance.pt"
load_args=(--init-from "$checkpoint")
if [[ -f "$run_dir/v3-last.pt" ]]; then load_args=(--resume "$run_dir/v3-last.pt"); fi
cmd=(python -m torch.distributed.run --nproc_per_node=4 --master_addr=127.0.0.1 --master_port=25814
  scripts/train_v3.py "${load_args[@]}" --output-dir "$run_dir"
  --appearance-recovery --batch-size 8 --micro-batch-size 4 --workers 4
  --wan-lr 2.5e-6 --v3-lr 2.5e-5 --wan-lr-floor 6.25e-7 --v3-lr-floor 6.25e-6
  --lpips-weight "$perceptual_weight" --lpips-size 128 --lpips-warmup-steps 200
  --max-steps "$max_steps" --eval-every 500 --save-every 500 --log-every 20
  --val-samples 64 --val-inference-steps 20 --val-pointcloud
  --appearance-min-delta 0.001 --lr-patience 2 --early-stop-patience 4)
if (( dry_run )); then printf '%q ' "${cmd[@]}"; printf '\nLog: %s\n' "$log_path"; exit 0; fi
mkdir -p "$project_root/logs"
"${cmd[@]}" 2>&1 | tee -a "$log_path"
