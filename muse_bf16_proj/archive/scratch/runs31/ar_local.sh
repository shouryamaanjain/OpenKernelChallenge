#!/bin/bash
# AR local check (container, under the GPU lock): A/B of the 9 AR twins vs their bases + probe-row exactness (candcheck)
cd /work/muse_bf16_proj
echo "== bucket_ab $(date -u +%T)"
REPS=201 timeout 1500 python scratch/runs31/bucket_ab.py scratch/runs31/exp_ar_ab.py pooler:1 pooler:8 pooler:16 unpooler:1 unpooler:8 unpooler:16 o:1 o:8 o:16 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -60
echo "== candcheck AR module $(date -u +%T)"
ONLY=pooler,unpooler,o timeout 1500 python scratch/pp/candcheck.py scratch/runs31/exp_ar_ab.py 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -10
echo "== done $(date -u +%T)"
