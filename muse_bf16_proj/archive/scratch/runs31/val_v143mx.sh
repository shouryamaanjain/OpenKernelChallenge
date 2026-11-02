#!/bin/bash
# validate sub_v143mx (MX twins at qkv m=1 / 8): tests, candcheck, near shapes around the MX buckets, held-out seeds
cd /work/muse_bf16_proj
F=scratch/runs31/sub_v143mx.py
echo "== tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck"; timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -20
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F qkv_gate:2 qkv_gate:3 qkv_gate:5 qkv_gate:7 qkv_gate:12 pooler:3 o:3 unpooler:6 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -16
for s in 7 1234; do echo "== seed $s qkv"; WSEED=$s ONLY=qkv_gate timeout 900 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror" | tail -5; done
