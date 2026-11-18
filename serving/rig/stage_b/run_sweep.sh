#!/bin/bash
# One timing sweep of the replica under the shared GPU lock (host flock around docker exec; the scripts do not lock).
# usage: run_sweep.sh <config-list-file> <tag>
set -e
LIST=$1
TAG=$2
CFGS=$(grep -v '^#' "$LIST" | tr '\n' ' ')
cd /home/ubuntu/okc-work/serving/rig/stage_b
flock /home/ubuntu/okc-work/.gpu.lock docker exec okc-serve bash -lc \
  "cd /work/serving/rig/stage_b && nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader && python stagerep.py --reps 7 --nst 512 --tag $TAG $CFGS && nvidia-smi --query-gpu=clocks.sm,temperature.gpu,power.draw --format=csv,noheader"
