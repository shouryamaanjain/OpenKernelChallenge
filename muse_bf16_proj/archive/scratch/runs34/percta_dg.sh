#!/bin/bash
# dg qkv m=128 base vs CH2 at 32 / 64 / 116 CTAs (N = 640 / 1280 / 2304; tiles of 80 rows x cluster 4)
cd /work/muse_bf16_proj
for c in "('dg', 128, 80, 4, 1107)" "('dg', 128, 80, 4, 21103)" "('dg', 128, 80, 4, 21102)"; do
  M=128 timeout 900 python scratch/runs34/percta.py scratch/runs34/sub_v169.py qkv_gate 8192 "$c" 640 1280 2304 2>&1 | grep -E "N=|rror|Traceback" | cut -c1-110
done
echo PERCTA_DONE
