#!/bin/bash
# validate a built submission: judge tests (no bench), candidate exactness, off-bucket shapes. usage: val_sub.sh sub_vNN.py [near shapes...]
cd /work/muse_bf16_proj
SUB=$1; shift
echo "== tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $SUB --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror" | tail -12
echo "== candcheck"; timeout 900 python scratch/pp/candcheck.py $SUB 2>&1 | grep -E "FAIL|bad|BAD|rror|skipped" | tail -20
if [ $# -gt 0 ]; then echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $SUB "$@" 2>&1 | grep -E "FAIL|bad|rror" | tail -20; fi
