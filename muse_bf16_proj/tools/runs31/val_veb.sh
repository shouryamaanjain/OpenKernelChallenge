#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs31/probe_veb.py
echo "== tests $(date -u +%T)"; timeout 1800 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|rejected|failed|\[diag\]" | cut -c1-300 | tail -20
echo "== candcheck $(date -u +%T)"; ONLY=pooler,unpooler timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|rror|skipped" | tail -20
echo "== nearcheck $(date -u +%T)"; timeout 900 python scratch/pp/nearcheck.py $F pooler:100 pooler:127 pooler:129 unpooler:100 unpooler:127 unpooler:129 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -24
echo "== done $(date -u +%T)"
echo "== nearcand VEB $(date -u +%T)"
timeout 900 python scratch/pp/nearcand.py $F unpooler:128 "('wqxp', 4, 3, 2, 134623232, 0)" 65 100 127 128 2>&1 | grep -E "NEARCAND|pick|rror" | tail -10
timeout 900 python scratch/pp/nearcand.py $F pooler:128 "('wqxp', 4, 3, 4, 134624768, 2)" 65 100 127 128 2>&1 | grep -E "NEARCAND|pick|rror" | tail -10
echo "== all done $(date -u +%T)"
