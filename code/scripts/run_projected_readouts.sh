#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=7 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=python
OUT=./exp/ablation_projected_readouts
mkdir -p "$OUT"
trap 'code=$?; printf "%s\n" "$code" > "$OUT/exit-code.txt"' EXIT
printf 'benchmark71\n' > "$OUT/phase.txt"
"$PY" -u scripts/evaluate_projected_readouts.py --output-dir "$OUT/vggt-g-lseg-s/benchmark71"
printf 'full_vggt_geometry_lseg_semantics\n' > "$OUT/phase.txt"
"$PY" -u scripts/evaluate_projected_readouts.py \
  --manifest configs/evaluation_unified_v1.json --output-dir "$OUT/vggt-g-lseg-s/full"
printf 'waiting_for_existing_wan71_cache\n' > "$OUT/phase.txt"
"$PY" -u - <<'PY'
from pathlib import Path
import json,time
root=Path('.')
evaluation=root/'exp/baseline-evaluation-audit/benchmark71/ours/evaluation.json'
while True:
    full=root/'exp/v3_appearance_lpips_s16500_test_unified_v1/exit-code.txt'
    if full.exists() and full.read_text().strip()!='0':
        raise RuntimeError('Existing Wan full evaluation failed; dependent projection stopped')
    jobs=json.loads((root/'exp/baseline-evaluation-audit/jobs.json').read_text())['jobs']
    if evaluation.exists() and jobs.get('ours-fixed71-rescore',{}).get('status')=='complete':
        break
    if jobs.get('ours-fixed71',{}).get('status')=='failed':
        raise RuntimeError('Existing Wan71 evaluation failed; dependent projection stopped')
    time.sleep(20)
print('WAN71_REFERENCE_READY',flush=True)
PY
printf 'wan_geometry_lseg_target_projection71\n' > "$OUT/phase.txt"
"$PY" -u scripts/evaluate_projected_readouts.py --geometry-source wan \
  --wan-evaluation exp/baseline-evaluation-audit/benchmark71/ours/evaluation.json \
  --wan-predictions exp/baseline-evaluation-audit/benchmark71/ours/predictions \
  --output-dir "$OUT/wan-g-lseg-s/benchmark71"
printf 'complete\n' > "$OUT/phase.txt"
date --iso-8601=seconds
