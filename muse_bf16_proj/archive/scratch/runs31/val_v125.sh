#!/bin/bash
cd /work/muse_bf16_proj
F=${1:-scratch/runs31/sub_v125.py}
echo "== compile $(date -u +%T)"; timeout 1800 python scratch/runs31/ctime_build.py $F 2>&1 | tail -2
bash scratch/runs31/val_v120.sh $F
