#!/bin/bash
# Usage (host): rig/bench/marlin_cfg_sweep.sh <tag> <tokens> <skews> <reps> "<configs>" ["<extra args>"]
# Runs marlin_cfg_sweep.py in okc-serve against rig/exp-tree; log + jsonl in rig/logs/marlin-cfg/.
tag=$1; tokens=$2; skews=$3; reps=$4; configs=$5; extra=${6:-}
docker exec okc-serve bash -lc "cd /work/serving/rig && PYTHONPATH=/work/serving/rig/exp-tree/python \
  python /work/serving/rig/bench/marlin_cfg_sweep.py --tokens $tokens --skews $skews --reps $reps \
  --configs '$configs' $extra --out /work/serving/rig/logs/marlin-cfg/$tag.jsonl" \
  > /home/ubuntu/okc-work/serving/rig/logs/marlin-cfg/$tag.log 2>&1
echo "exit $?"
