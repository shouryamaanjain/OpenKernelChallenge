#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs31/sub_v114b.py
echo "== tests"; timeout 1800 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|\[tune\] unpooler m=(1|8):" | cut -c1-600 | tail -14
echo "== candcheck"; ONLY=unpooler timeout 1800 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -20
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F unpooler:1 unpooler:2 unpooler:3 unpooler:5 unpooler:7 unpooler:9 o:3 pooler:5 qkv_gate:3 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -24
