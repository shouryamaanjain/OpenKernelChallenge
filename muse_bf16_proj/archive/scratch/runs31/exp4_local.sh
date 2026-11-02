#!/bin/bash
# exp4 local: tests, qkv candcheck, cold A/B of the qkv m=1/8/16 buckets (cluster-8 WK2 twins vs the picks)
cd /work/muse_bf16_proj
F=scratch/runs31/exp4.py
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck qkv $(date -u +%T)"; ONLY=qkv_gate timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
echo "== bucket_ab $(date -u +%T)"; REPS=151 timeout 1500 python scratch/runs31/bucket_ab.py $F qkv_gate:1 qkv_gate:8 qkv_gate:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -70
MOD=muse_proj_exp4
echo "== stack audit"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
echo "== done $(date -u +%T)"
