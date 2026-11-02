#!/bin/bash
# exp18 local: BQM (qkv 132 CTAs x 32 main warps, piece on warps 0..11, combine on warp 31) vs the qkv m=1/8 picks
cd /work/muse_bf16_proj
F=scratch/runs31/exp18.py; MOD=muse_proj_exp18
echo "== bucket_ab $(date -u +%T)"; REPS=151 timeout 2400 python scratch/runs31/bucket_ab.py $F qkv_gate:1 qkv_gate:8 2>&1 | grep -v -E "^\[(tune|occ)\]" | grep -E " us \||rror|Traceback|skipped" | head -40
echo "== regs"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -A1 "kernILi1ELi1ELi32ELi1E" | grep -o "kernILi[^P]*\|REG:[0-9]*\|STACK:[0-9]*" | paste - - - | sed "s/kernILi//; s/ELi/,/g" | sort -u
echo "== candcheck $(date -u +%T)"; ONLY=qkv_gate timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -6
echo "== done $(date -u +%T)"
