#!/bin/bash
cd /work/muse_bf16_proj
for F in scratch/runs31/sub_v118v.py scratch/runs31/probe_mqdpl.py; do
echo "== $F tests $(date -u +%T)"; timeout 1800 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror|rejected|failed" | cut -c1-120 | grep -c PASS
echo "== $F candcheck pooler,unpooler $(date -u +%T)"; ONLY=pooler,unpooler timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -5
done
echo "all done $(date -u +%T)"
