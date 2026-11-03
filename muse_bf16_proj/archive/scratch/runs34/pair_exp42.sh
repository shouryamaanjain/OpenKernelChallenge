#!/bin/bash
# H100 judge-style A/B of exp42's mq OCC twins vs the picks (pairtest.py takes the GPU lock itself)
cd /work/muse_bf16_proj
F=scratch/runs34/exp42.py
P=scratch/runs33/pairtest.py
timeout 900 python $P $F qkv_gate:32 "decode 32" "('wq', 32, 1, 3, 16, 16, 1, 4, 1)" "('mq', 4, 1, 4, 2, 4, 1, 131328, 2)" "('mq', 4, 2, 2, 2, 4, 1, 65792, 4)" 2>&1 | tail -3
timeout 900 python $P $F pooler:32 "decode 32" "('mq', 4, 1, 8, 2, 8, 1, 256)" "('mq', 4, 1, 4, 2, 4, 1, 131328, 2)" "('mq', 4, 2, 2, 2, 4, 1, 65792, 4)" 2>&1 | tail -3
timeout 900 python $P $F unpooler:32 "decode 32" "('wq', 32, 1, 1, 12, 12, 1, 4, 1)" "('mq', 4, 1, 4, 2, 4, 1, 131328)" "('mq', 4, 2, 2, 2, 4, 1, 65792, 2)" 2>&1 | tail -3
timeout 900 python $P $F o:32 "decode 32" "('ol', 32)" "('mq', 4, 1, 4, 2, 4, 1, 131328)" "('mq', 4, 2, 2, 2, 4, 1, 65792, 2)" 2>&1 | tail -3
echo "pair done $(date -u +%T)"
