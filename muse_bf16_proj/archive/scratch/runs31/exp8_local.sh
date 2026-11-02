#!/bin/bash
# exp8 local: router rtz / rtzy ring depth (STG 3 / 4 / 5) twins: tests, candcheck router, cold A/B
cd /work/muse_bf16_proj
F=scratch/runs31/exp8.py
echo "== tests $(date -u +%T)"; timeout 1200 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck router $(date -u +%T)"; ONLY=router timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -8
echo "== bucket_ab $(date -u +%T)"; REPS=201 timeout 1500 python scratch/runs31/bucket_ab.py $F router:128 router:256 2>&1 | grep -v -E "^\[(tune|occ)\]" | tail -20
echo "== done $(date -u +%T)"
