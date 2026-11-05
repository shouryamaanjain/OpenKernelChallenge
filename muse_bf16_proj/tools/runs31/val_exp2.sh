#!/bin/bash
# exp2 re-validation after dropping the unpooler m=32 (4,1,2,2) WR8 twin (launch "invalid argument"): tests, candcheck,
# local A/B of the buckets the first pass did not reach (nearcheck / og guard passed on the first build, same code)
cd /work/muse_bf16_proj
F=scratch/runs31/exp2.py
echo "== exp2 tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -10
echo "== exp2 candcheck"; ONLY=o,pooler,unpooler timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -10
echo "== exp2 bucket A/B"; REPS=101 timeout 1500 python scratch/runs31/bucket_ab.py $F unpooler:32 unpooler:16 o:32 2>&1 | grep -v "^\[" | tail -30
