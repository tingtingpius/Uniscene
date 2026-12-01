#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=7 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
decoder_run_dir=./runs/ablation_wan16500_lseg_decoder
decoder_eval_dir=./exp/ablation_wan16500_lseg_decoder
decoder_python=python
mkdir -p "$decoder_run_dir" "$decoder_eval_dir" logs
exec 9>./exp/baseline-evaluation-audit/lseg-decoder-training.lock
flock -n 9 || exit 73
exec >>logs/ablation_wan16500_lseg_decoder.log 2>&1
trap 'decoder_rc=$?; printf "%s\n" "$decoder_rc" > "$decoder_eval_dir/exit-code.txt"; if [ "$decoder_rc" -ne 0 ]; then printf "failed\n" > "$decoder_eval_dir/phase.txt"; fi' EXIT
printf 'ABLATION_LAUNCH\n'
date -Is
if [ ! -f "$decoder_run_dir/finished.json" ]; then
    resume_args=()
    if [ -f "$decoder_run_dir/decoder-last.pt" ]; then resume_args=(--resume "$decoder_run_dir/decoder-last.pt"); fi
    printf 'training\n' > "$decoder_eval_dir/phase.txt"
    "$decoder_python" -u scripts/train_lseg_semantic_ablation.py \
        --output-dir "$decoder_run_dir" --max-steps 40000 --batch-size 32 --micro-batch-size 16 \
        --val-samples 64 --eval-every 500 --workers 2 --log-every 20 --memory-budget-gb 16 \
        "${resume_args[@]}"
fi
printf 'evaluating-fixed71\n' > "$decoder_eval_dir/phase.txt"
"$decoder_python" -u scripts/evaluate_lseg_semantic_ablation.py \
    --checkpoint "$decoder_run_dir/decoder-best-miou.pt" --output-dir "$decoder_eval_dir/benchmark71" \
    --manifest configs/evaluation_unified_v1.json
printf 'evaluating-full\n' > "$decoder_eval_dir/phase.txt"
"$decoder_python" -u scripts/evaluate_lseg_semantic_ablation.py \
    --checkpoint "$decoder_run_dir/decoder-best-miou.pt" --output-dir "$decoder_eval_dir/full" \
    --manifest configs/evaluation_unified_v1.json
printf 'complete\n' > "$decoder_eval_dir/phase.txt"
printf 'ABLATION_COMPLETE\n'
date -Is
