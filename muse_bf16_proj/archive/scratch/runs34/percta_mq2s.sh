#!/bin/bash
# pooler m=32: incumbent mq (4,1,8,2,8) R=32 full K vs R=64 cluster-pair K split (S=2): x traffic halved, 128 CTAs
cd /work/muse_bf16_proj
for c in "('mq', 4, 1, 8, 2, 8, 1, 256)" "('mq', 4, 2, 4, 2, 8, 1, 256, 2)" "('mq', 4, 2, 4, 2, 6, 1, 256, 2)" "('mq', 4, 2, 2, 2, 8, 1, 256, 2)" "('mq', 4, 2, 4, 2, 8, 1, 1280, 2)"; do
  M=32 timeout 900 python scratch/runs34/percta.py scratch/runs34/exp_mq2s.py pooler 8192 "$c" 2048 4096 2>&1 | grep -E "N=|rror|Traceback|failed" | cut -c1-170
done
echo PERCTA_DONE
