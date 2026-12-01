#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=7 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
geometry_run_dir=./runs/ablation_vggt_geometry_readout
geometry_eval_dir=./exp/ablation_vggt_geometry_readout
geometry_python=python
mkdir -p "$geometry_run_dir" "$geometry_eval_dir" logs
exec 9>./exp/baseline-evaluation-audit/vggt-geometry-training.lock
flock -n 9 || exit 73
exec > >(tee -a logs/ablation_vggt_geometry_readout.log) 2>&1
trap 'geometry_rc=$?; printf "%s\n" "$geometry_rc" > "$geometry_eval_dir/exit-code.txt"; if [ "$geometry_rc" -ne 0 ]; then printf "failed\n" > "$geometry_eval_dir/phase.txt"; fi' EXIT
printf 'VGGT_GEOMETRY_ABLATION_LAUNCH\n'
date -Is
if [ ! -f "$geometry_run_dir/finished.json" ]; then
    resume_args=()
    if [ -f "$geometry_run_dir/geometry-last.pt" ]; then resume_args=(--resume "$geometry_run_dir/geometry-last.pt"); fi
    printf 'training\n' > "$geometry_eval_dir/phase.txt"
    "$geometry_python" -u scripts/train_vggt_geometry_ablation.py \
        --output-dir "$geometry_run_dir" --max-steps 40000 --batch-size 32 --micro-batch-size 4 \
        --val-samples 64 --eval-every 500 --workers 2 --log-every 20 --memory-budget-gb 16 \
        "${resume_args[@]}"
fi
printf 'evaluating-fixed71\n' > "$geometry_eval_dir/phase.txt"
"$geometry_python" -u scripts/evaluate_vggt_geometry_ablation.py \
    --checkpoint "$geometry_run_dir/geometry-best-cd.pt" --output-dir "$geometry_eval_dir/benchmark71" \
    --manifest configs/evaluation_unified_v1.json --semantic-sources both
printf 'evaluating-full\n' > "$geometry_eval_dir/phase.txt"
"$geometry_python" -u scripts/evaluate_vggt_geometry_ablation.py \
    --checkpoint "$geometry_run_dir/geometry-best-cd.pt" --output-dir "$geometry_eval_dir/full" \
    --manifest configs/evaluation_unified_v1.json --semantic-sources both
printf 'complete\n' > "$geometry_eval_dir/phase.txt"
printf 'VGGT_GEOMETRY_ABLATION_COMPLETE\n'
date -Is
