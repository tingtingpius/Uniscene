#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=.
OUT=${SCANNET_OUT:-data/scannet}
PYTHON=python

if [[ "${SCANNET_TOS_ACCEPTED:-0}" != 1 ]]; then
  echo "Read and accept http://kaldir.vc.cit.tum.de/scannet/ScanNet_TOS.pdf, then set SCANNET_TOS_ACCEPTED=1." >&2
  exit 2
fi

free_gb=$(df --output=avail -BG /data | tail -1 | tr -dc '0-9')
if (( free_gb < 115 )); then
  echo "Need at least 115 GB free on /data; found ${free_gb} GB." >&2
  exit 1
fi

cd "$ROOT"
mkdir -p "$OUT"
mapfile -t scenes < <("$PYTHON" - <<'PY'
import json
p=json.load(open("configs/scannet_scenes_split.json"))
print(*dict.fromkeys(p["train"]+p["val"]+p["test"]), sep="\n")
PY
)

printf '\n' | "$PYTHON" download-scannet.py -o "$OUT" --label_map
for scene in "${scenes[@]}"; do
  printf '\n\n' | "$PYTHON" download-scannet.py -o "$OUT" --id "$scene" --type .sens --skip_existing
  printf '\n' | "$PYTHON" download-scannet.py -o "$OUT" --id "$scene" --type _2d-label-filt.zip --skip_existing
  printf '\n' | "$PYTHON" download-scannet.py -o "$OUT" --id "$scene" --type _2d-instance-filt.zip --skip_existing
done

echo "ScanNet subset ready: $OUT/scans (${#scenes[@]} scenes)"
