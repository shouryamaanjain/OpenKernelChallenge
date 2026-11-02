#!/bin/bash
# exp13 local: qkv m=16 cluster-pair (2,1,8,2) twins at OB 3 / 2 (132 SMs instead of cluster-4's 124)
cd /work/muse_bf16_proj
F=scratch/runs31/exp13.py; MOD=muse_proj_exp13
echo "== bucket_ab $(date -u +%T)"; REPS=151 timeout 1800 python scratch/runs31/bucket_ab.py $F qkv_gate:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -12
echo "== regs"; cuobjdump --dump-resource-usage /root/.cache/torch_extensions/py312_cu130/$MOD/$MOD.so 2>/dev/null | grep -A1 "ILi2ELi1ELi8ELi2E" | grep -o "REG:[0-9]*\|STACK:[0-9]*" | paste - - | sort | uniq -c
echo "== candcheck $(date -u +%T)"; ONLY=qkv_gate timeout 1800 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -6
echo "== done $(date -u +%T)"
