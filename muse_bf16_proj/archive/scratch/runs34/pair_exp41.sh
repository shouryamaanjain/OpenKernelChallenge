#!/bin/bash
# H100 judge-style A/B of exp41's mq LW twins vs the incumbents (pairtest.py takes the GPU lock itself)
cd /work/muse_bf16_proj
F=scratch/runs34/exp41.py
P=scratch/runs33/pairtest.py
timeout 900 python $P $F pooler:32 "decode 32" "('mq', 4, 1, 8, 2, 8, 1, 256)" "('mq', 4, 1, 8, 2, 8, 1, 16640)" 2>&1 | tail -4
timeout 900 python $P $F unpooler:32 "decode 32" "('wq', 32, 1, 1, 12, 12, 1, 4, 1)" "('mq', 4, 2, 4, 2, 4, 1, 256)" "('mq', 4, 2, 4, 2, 4, 1, 16640)" 2>&1 | tail -4
timeout 900 python $P $F qkv_gate:32 "decode 32" "('wq', 32, 1, 3, 16, 16, 1, 4, 1)" "('mq', 4, 2, 4, 2, 4, 1, 256, 3)" "('mq', 4, 2, 4, 2, 4, 1, 16640, 3)" 2>&1 | tail -4
timeout 900 python $P $F o:32 "decode 32" "('ol', 32)" "('mq', 4, 2, 4, 2, 4, 1, 256)" "('mq', 4, 2, 4, 2, 4, 1, 16640)" 2>&1 | tail -4
timeout 900 python $P $F unpooler:16 "decode 16" "('rd', 2, 2, 4, 1, 4503874513668145)" "('mq', 2, 2, 6, 2, 6, 1, 256)" "('mq', 2, 2, 6, 2, 6, 1, 16640)" 2>&1 | tail -4
timeout 900 python $P $F pooler:16 "decode 16" "('rd', 2, 2, 8, 1, 13519603573457009)" "('mq', 2, 1, 8, 2, 8, 1, 256)" "('mq', 2, 1, 8, 2, 8, 1, 16640)" "('mq', 2, 1, 8, 2, 8, 1, 49408)" 2>&1 | tail -5
echo "pair done $(date -u +%T)"
