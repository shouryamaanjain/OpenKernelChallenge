#!/bin/bash
# exp10 local: deeper cp.async rings (CP 2 / 3) for the big-stream picks; tests, candcheck, stack, A/B
cd /work/muse_bf16_proj
F=scratch/runs31/exp10.py
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck $(date -u +%T)"; ONLY=pooler,unpooler timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
MOD=muse_proj_exp10
echo "== stack audit"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
echo "== bucket_ab $(date -u +%T)"; REPS=151 timeout 1800 python scratch/runs31/bucket_ab.py $F pooler:1 pooler:8 pooler:16 unpooler:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -40
echo "== done $(date -u +%T)"
