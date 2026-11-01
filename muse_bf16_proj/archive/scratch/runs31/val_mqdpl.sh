#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs31/probe_mqdpl.py
echo "== tests"; timeout 1800 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|rejected|failed|\[diag\]|\[tune\] pooler m=128" | cut -c1-400 | tail -16
echo "== candcheck"; ONLY=pooler,unpooler timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -10
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F pooler:100 pooler:127 pooler:64 pooler:33 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -10
echo "== seeds"; for s in 7 1234; do WSEED=$s ONLY=pooler timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -4; done
