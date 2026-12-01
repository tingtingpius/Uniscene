#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=./exp/ablation_projected_readouts
wait_result() {
  while [[ ! -f "$1" ]]; do
    if [[ -f "$OUT/exit-code.txt" ]] && [[ $(cat "$OUT/exit-code.txt") != 0 ]]; then
      printf 'Projection evaluation failed; result composition stopped.\n' >&2
      exit 1
    fi
    sleep 20
  done
}
wait_result "$OUT/vggt-g-lseg-s/full/evaluation.json"
python3 scripts/compose_branch_ablations.py --cohort full
wait_result "$OUT/wan-g-lseg-s/benchmark71/evaluation.json"
python3 scripts/compose_branch_ablations.py --cohort benchmark71
printf 'RESULT_COMPOSITION_COMPLETE\n'
