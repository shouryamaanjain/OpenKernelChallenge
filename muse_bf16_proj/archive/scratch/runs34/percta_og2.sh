#!/bin/bash
cd /work/muse_bf16_proj
for rep in 1 2; do
for c in "('og', 128, 1, 1, 8, 1)" "('og', 128, 1, 1, 4, 1, 16384)"; do
  M=128 timeout 900 python scratch/runs34/percta.py scratch/runs34/sub_v167.py o 1024 "$c" 2048 4096 8192 2>&1 | grep -E "N=|rror|Traceback" | cut -c1-80
done
done
echo PERCTA_DONE
