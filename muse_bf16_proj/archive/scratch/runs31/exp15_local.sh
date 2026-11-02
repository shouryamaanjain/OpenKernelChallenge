#!/bin/bash
# exp15 local: m=16 occupancy twins (32 warps/SM at 64 regs: unpooler (2,1,8,1) OB4, pooler (2,1,16,1) OB2, o (2,*,8,1) OB4;
# XJ2 + LEAN + VE (+ TL2 / VEE)) + qkv m=16 (2,1,8,2) cluster pairs; A/B, regs, then the full validation
cd /work/muse_bf16_proj
F=scratch/runs31/exp15.py; MOD=muse_proj_exp15
echo "== bucket_ab $(date -u +%T)"; REPS=101 timeout 2400 python scratch/runs31/bucket_ab.py $F pooler:16 unpooler:16 o:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -30
echo "== regs"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -A1 "ELi2ELi4ELi0ELi\|ELi2ELi2ELi0ELi8ELi1073750017\|ELi2ELi2ELi0ELi8ELi1" | grep -o "kernILi[^P]*\|REG:[0-9]*\|STACK:[0-9]*" | paste - - - | sed "s/kernILi//; s/ELi/,/g" | sort -u | head -20
bash scratch/runs31/val_v144.sh $F
echo "== done $(date -u +%T)"
