#!/bin/bash
cd /work/muse_bf16_proj
echo "== tests"; timeout 1500 python /work/harness/run.py /work/muse_bf16_proj sub_v101.py --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror" | tail -12
echo "== candcheck unpooler"; ONLY=unpooler timeout 900 python scratch/pp/candcheck.py sub_v101.py 2>&1 | grep -E "wqx|FAIL|bad|BAD|rror|skipped" | tail -20
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py sub_v101.py unpooler:33 unpooler:100 unpooler:128 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -20
