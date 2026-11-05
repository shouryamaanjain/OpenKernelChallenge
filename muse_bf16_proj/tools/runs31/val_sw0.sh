#!/bin/bash
cd /work/muse_bf16_proj
F=$1
echo "== tests"; timeout 1500 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|\[tune\] (o|pooler|unpooler|qkv_gate) m=(1|8|16):" | cut -c1-600 | tail -40
echo "== candcheck"; ONLY=o,pooler,unpooler,qkv_gate timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped|274890" | tail -30
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F o:3 o:9 o:12 pooler:5 pooler:12 qkv_gate:3 qkv_gate:12 unpooler:7 unpooler:12 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -20
