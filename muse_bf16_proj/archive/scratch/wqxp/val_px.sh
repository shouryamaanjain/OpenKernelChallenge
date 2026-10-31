#!/bin/bash
# focused validation of a v108e + wqxp build: full tests (compile + 9 tests), candcheck of pooler / qkv, nearcheck in the m=128 bucket
cd /work/muse_bf16_proj
F=$1
echo "== tests"; timeout 1500 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|\[tune\] (pooler|qkv_gate) m=128" | cut -c1-900 | tail -20
echo "== candcheck"; ONLY=pooler,qkv_gate timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped|wqxp" | tail -20
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F pooler:100 pooler:64 pooler:127 qkv_gate:100 qkv_gate:64 qkv_gate:127 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -12
