#!/bin/bash
cd /work/muse_bf16_proj
for s in 7 1234; do echo "== seed $s $(date -u +%T)"; WSEED=$s ONLY=pooler,unpooler,o,qkv_gate timeout 2400 python scratch/pp/candcheck.py scratch/runs31/exp15b.py 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -4; done
echo "== done $(date -u +%T)"
