#!/bin/bash
cd /work/muse_bf16_proj
F=${1:-scratch/runs31/sub_v120.py}
echo "== tests $(date -u +%T)"; timeout 1800 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|rejected|failed" | cut -c1-160 | tail -12
echo "== candcheck $(date -u +%T)"; ONLY=pooler,qkv_gate,o,unpooler timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -10
echo "== nearcheck $(date -u +%T)"; timeout 1200 python scratch/pp/nearcheck.py $F qkv_gate:3 qkv_gate:12 pooler:5 pooler:12 o:3 o:12 unpooler:3 unpooler:12 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -18
echo "== seeds $(date -u +%T)"; for s in 7 1234; do WSEED=$s ONLY=qkv_gate,pooler timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -4; done
echo "done $(date -u +%T)"
