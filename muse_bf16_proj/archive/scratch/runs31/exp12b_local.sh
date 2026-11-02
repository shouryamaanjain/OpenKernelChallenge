#!/bin/bash
# exp12 local: GS (cluster-free K split, u64 fixed-point combine) qkv m=1/8 candidates; A/B, stack, candcheck, tests
cd /work/muse_bf16_proj
F=scratch/runs31/exp12b.py
MOD=muse_proj_exp12bb
echo "== bucket_ab $(date -u +%T)"; REPS=101 timeout 1800 python scratch/runs31/bucket_ab.py $F qkv_gate:1 qkv_gate:8 qkv_gate:16 unpooler:1 unpooler:8 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -40
echo "== stack audit"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -A1 "ILi1ELi1ELi8ELi4ELi1ELi1ELi0ELi5" | grep -o "REG:[0-9]*\|STACK:[0-9]*" | paste - - | sort | uniq -c
echo "== candcheck $(date -u +%T)"; ONLY=qkv_gate,unpooler timeout 1800 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== done $(date -u +%T)"
