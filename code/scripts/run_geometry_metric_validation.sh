#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=4,5,6,7
export TOKENIZERS_PARALLELISM=false
python - <<'CHECK'
import torch
from pathlib import Path
from uni3r.joint_alignment import GEOMETRY_CONTRACT
p=Path('runs/vb_metric_registration_smoke/checkpoint-stage3-last.pt')
state=torch.load(p,map_location='cpu')
assert state['global_step']==15003 and state['geometry_contract']==GEOMETRY_CONTRACT
for rank in range(4):
 shard=torch.load(str(p)+f'.rank{rank}',map_location='cpu')
 assert shard['optimizer'] and shard['rng']
print('CHECKPOINT_OK: step15003 main and all four optimizer/RNG shards',flush=True)
CHECK
python -m torch.distributed.run --standalone --nproc_per_node=4 scripts/evaluate_joint_alignment.py  --backend visionbanana --checkpoint runs/vb_metric_registration_smoke/checkpoint-stage3-last.pt  --split val --num-scenes 64 --manifest configs/evaluation_metric_registration_val64_v1.json  --output runs/vb_metric_registration_smoke/evaluation-val64-s15003.json  --panel-dir runs/vb_metric_registration_smoke/panels-val64-s15003 --max-panels 16
echo METRIC_EVALUATION_SUCCESS
