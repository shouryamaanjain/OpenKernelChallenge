#!/bin/bash
# o m=32 OCC base vs X3 twins at reduced grids and full grid (percta.py takes the GPU lock itself)
cd /work/muse_bf16_proj
for c in "('mq', 4, 1, 4, 2, 4, 1, 131328)" "('mq', 4, 1, 4, 2, 4, 1, 132352)" "('mq', 4, 1, 4, 2, 4, 1, 65792)" "('mq', 4, 1, 4, 2, 4, 1, 66816)"; do
  M=32 timeout 900 python scratch/runs34/percta.py scratch/runs34/sub_v165.py o 1024 "$c" 1024 2048 8192 2>&1 | grep -E "N=|rror|Traceback" | cut -c1-110
done
echo PERCTA_DONE
