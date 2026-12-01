#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ASG_ROOT:-$(dirname "$SCRIPT_DIR")}"
OUTPUT="${ASG_OUTPUT:-checkpoints/asg_v2_wan1_3b}"
GPUS="${CUDA_VISIBLE_DEVICES:-4,5,6,7}"
STATUS_LOG="${ASG_STATUS_LOG:-logs/asg_v2_pipeline-status.log}"
PIPELINE_LOG="${ASG_PIPELINE_LOG:-logs/asg_v2_pipeline.log}"
CURRENT_1G_SESSION="${ASG_1G_SESSION:-asg_v2_stage1g}"

cd "$ROOT"
mkdir -p logs "$OUTPUT"

status() {
  while true; do
    {
      echo "===== $(date --iso-8601=seconds) ====="
      tmux list-sessions 2>&1 || true
      tail -1 logs/asg_v2_stage1g.log 2>/dev/null || true
      tail -1 logs/asg_v2_stage1s.log 2>/dev/null || true
      tail -1 logs/asg_v2_stage3.log 2>/dev/null || true
      df -h /data | tail -1
      nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
        --format=csv,noheader,nounits | sed -n '5,8p'
    } >> "$STATUS_LOG"
    sleep 1200
  done
}

require_space() {
  local free_gb
  free_gb=$(df --output=avail -BG /data | tail -1 | tr -dc '0-9')
  if (( free_gb < 15 )); then
    echo "only ${free_gb} GB free on /data; pipeline stopped before next stage" \
      | tee -a "$PIPELINE_LOG"
    exit 1
  fi
}

run_stage() {
  local stage="$1" log="$2"
  shift 2
  require_space
  echo "[$(date --iso-8601=seconds)] starting stage $stage" | tee -a "$PIPELINE_LOG"
  CUDA_VISIBLE_DEVICES="$GPUS" bash scripts/train_asg_v2.sh \
    --stage "$stage" --output-dir "$OUTPUT" --epochs 60 \
    --batch-size 1 --workers 1 --log-every 20 --save-every 500 \
    "$@" 2>&1 | tee -a "$log"
  echo "[$(date --iso-8601=seconds)] stage $stage completed" | tee -a "$PIPELINE_LOG"
}

status &
STATUS_PID=$!
trap 'kill "$STATUS_PID" 2>/dev/null || true' EXIT

echo "[$(date --iso-8601=seconds)] waiting for existing stage 1g" \
  | tee -a "$PIPELINE_LOG"
while tmux has-session -t "$CURRENT_1G_SESSION" 2>/dev/null; do
  sleep 60
done

GEOMETRY="$OUTPUT/checkpoint-stage1g-best-score.pt"
if [[ ! -s "$GEOMETRY" ]]; then
  echo "stage 1g ended without $GEOMETRY; pipeline stopped" | tee -a "$PIPELINE_LOG"
  exit 1
fi

run_stage 1s logs/asg_v2_stage1s.log

SEMANTICS="$OUTPUT/checkpoint-stage1s-best-score.pt"
if [[ ! -s "$SEMANTICS" ]]; then
  echo "stage 1s ended without $SEMANTICS; pipeline stopped" | tee -a "$PIPELINE_LOG"
  exit 1
fi

run_stage 3 logs/asg_v2_stage3.log \
  --geometry-ckpt "$GEOMETRY" --semantic-ckpt "$SEMANTICS"

echo "[$(date --iso-8601=seconds)] ASG-v2 training pipeline completed" \
  | tee -a "$PIPELINE_LOG"
