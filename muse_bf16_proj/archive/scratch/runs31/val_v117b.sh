#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs31/sub_v117b.py
echo "== tests"; timeout 1800 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|rejected|failed" | cut -c1-300 | tail -14
echo "== candcheck"; ONLY=o,pooler,unpooler,qkv_gate timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -20
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F o:3 o:9 pooler:3 pooler:5 pooler:12 qkv_gate:3 qkv_gate:5 qkv_gate:12 unpooler:2 unpooler:6 unpooler:12 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -24
