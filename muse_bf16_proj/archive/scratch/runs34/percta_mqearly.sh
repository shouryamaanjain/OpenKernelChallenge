#!/bin/bash
# pooler m=32 mq base (256) vs EARLY (262400) at reduced grids (N 1024 / 2048 -> 32 / 64 CTAs) and full grid (4096)
cd /work/muse_bf16_proj
for c in "('mq', 4, 1, 8, 2, 8, 1, 256)" "('mq', 4, 1, 8, 2, 8, 1, 262400)"; do
  M=32 timeout 900 python scratch/runs34/percta.py scratch/runs34/exp55.py pooler 8192 "$c" 1024 2048 4096 2>&1 | grep -E "N=|rror|Traceback" | cut -c1-120
done
echo PERCTA_DONE
