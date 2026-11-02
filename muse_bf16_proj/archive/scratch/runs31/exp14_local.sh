#!/bin/bash
# exp14 local: m=16 occupancy twins (pooler (2,*,16,1) OB2, unpooler (2,*,8,1) OB4, XJ2 + LEAN + VE) + qkv m=16 (2,1,8,2)
cd /work/muse_bf16_proj
F=scratch/runs31/exp14.py; MOD=muse_proj_exp14
echo "== bucket_ab $(date -u +%T)"; REPS=101 timeout 2400 python scratch/runs31/bucket_ab.py $F pooler:16 unpooler:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -20
echo "== regs"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -A1 "kernILi2ELi[12]ELi16ELi1E\|kernILi2ELi[12]ELi8ELi1E" | grep -o "kernILi[^P]*\|REG:[0-9]*\|STACK:[0-9]*" | paste - - - | sed "s/kernILi//; s/ELi/,/g" | sort -u
echo "== candcheck $(date -u +%T)"; ONLY=pooler,unpooler,qkv_gate timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -6
echo "== done $(date -u +%T)"
