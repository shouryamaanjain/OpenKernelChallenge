#!/bin/bash
cd /work/muse_bf16_proj
F=$1
echo "== tests"; timeout 1800 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|\[tune\] (pooler|unpooler|qkv_gate) m=(1|8):" | cut -c1-900 | tail -40
echo "== candcheck"; ONLY=pooler,unpooler,qkv_gate timeout 1800 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped|, 8, 2, " | tail -40
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F pooler:5 pooler:3 qkv_gate:3 qkv_gate:5 qkv_gate:7 unpooler:2 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -20
