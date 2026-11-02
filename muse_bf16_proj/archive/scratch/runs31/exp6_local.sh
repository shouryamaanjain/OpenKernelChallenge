#!/bin/bash
# exp6 local: tests, qkv candcheck + seed 99, stack audit (TL2 twins of qkv m=1/8 bases)
cd /work/muse_bf16_proj
F=scratch/runs31/exp6.py
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck qkv $(date -u +%T)"; ONLY=qkv_gate timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
echo "== seed 99 candcheck qkv"; WSEED=99 ONLY=qkv_gate timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
MOD=muse_proj_exp6
echo "== stack audit"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
echo "== done $(date -u +%T)"
