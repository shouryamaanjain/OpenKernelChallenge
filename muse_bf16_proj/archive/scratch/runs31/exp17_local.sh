#!/bin/bash
# exp17 local: exp15b + CP2 variants of the m=16 occupancy twins (+UN2 / VEE)
cd /work/muse_bf16_proj
F=scratch/runs31/exp17.py; MOD=muse_proj_exp17
echo "== bucket_ab $(date -u +%T)"; REPS=101 timeout 2400 python scratch/runs31/bucket_ab.py $F pooler:16 unpooler:16 o:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | grep -E " us \||rror|Traceback" | head -60
echo "== stack"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -o 'STACK:[0-9]*' | sort | uniq -c
cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -A1 "ELi2ELi1ELi16ELi1ELi1ELi1ELi2ELi2ELi2\|ELi2ELi1ELi8ELi1ELi1ELi1ELi2ELi4ELi2" | grep -o "kernILi[^P]*\|REG:[0-9]*\|STACK:[0-9]*" | paste - - - | sed "s/kernILi//; s/ELi/,/g" | sort -u
echo "== done $(date -u +%T)"
