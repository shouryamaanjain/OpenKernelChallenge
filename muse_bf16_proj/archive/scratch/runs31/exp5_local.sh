#!/bin/bash
# exp5 local: tests, o candcheck, cold A/B of o m=1/8 (WR4 = 128 CTAs x 1024 threads twins vs the 512-CTA picks), stack audit
cd /work/muse_bf16_proj
F=scratch/runs31/exp5.py
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck o $(date -u +%T)"; ONLY=o,unpooler timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
echo "== bucket_ab $(date -u +%T)"; REPS=201 timeout 1500 python scratch/runs31/bucket_ab.py $F o:8 unpooler:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -40
MOD=muse_proj_exp5
echo "== stack audit"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
echo "== done $(date -u +%T)"
