#!/bin/bash
# exp9 local: unpooler slice structures with fewer warps per CTA and all units in one / two steps; tests, candcheck, A/B
cd /work/muse_bf16_proj
F=scratch/runs31/exp9.py
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck unpooler $(date -u +%T)"; ONLY=unpooler timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
MOD=muse_proj_exp9
echo "== stack audit"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
echo "== bucket_ab $(date -u +%T)"; REPS=301 timeout 1500 python scratch/runs31/bucket_ab.py $F unpooler:1 unpooler:8 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -24
echo "== done $(date -u +%T)"
