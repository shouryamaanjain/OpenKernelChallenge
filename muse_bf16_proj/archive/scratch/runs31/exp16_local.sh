#!/bin/bash
# exp16 local: XS twins (x slice in shared memory, XJ 2) of the o picks m=1/8/16 + rd o m=32 WR2/WR4 with and without XS
cd /work/muse_bf16_proj
F=scratch/runs31/exp16.py; MOD=muse_proj_exp16
echo "== bucket_ab $(date -u +%T)"; REPS=151 timeout 2400 python scratch/runs31/bucket_ab.py $F o:1 o:8 o:16 o:32 2>&1 | grep -v -E "^\[(tune|occ)\]" | grep -E " us \||rror|Traceback|error:" | head -60
echo "== stack"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
echo "== done $(date -u +%T)"
