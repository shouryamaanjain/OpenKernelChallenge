#!/bin/bash
# qkv m=32 full grid (N 2304, K 8192): wq pick vs mq 96-row tiles x cluster-5 K split (120 CTAs)
cd /work/muse_bf16_proj
for c in "('wq', 32, 1, 3, 16, 16, 1, 4, 1)" "('mq', 4, 3, 2, 2, 6, 1, 256, 5)" "('mq', 4, 3, 4, 2, 6, 1, 256, 5)" "('mq', 4, 3, 2, 2, 4, 1, 256, 5)" "('mq', 4, 3, 4, 2, 4, 1, 1280, 5)"; do
  M=32 timeout 900 python scratch/runs34/percta.py scratch/runs34/exp_mq96.py qkv_gate 8192 "$c" 2304 2>&1 | grep -E "N=|rror|Traceback|failed" | cut -c1-160
done
echo PERCTA_DONE
