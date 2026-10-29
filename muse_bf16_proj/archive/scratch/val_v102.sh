#!/bin/bash
cd /work/muse_bf16_proj
echo "== tests"; timeout 1500 python /work/harness/run.py /work/muse_bf16_proj sub_v102.py --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror" | tail -12
echo "== candcheck unpooler,router"; ONLY=unpooler,router timeout 900 python scratch/pp/candcheck.py sub_v102.py 2>&1 | grep -E "wqx|rtz|FAIL|bad|BAD|rror|skipped" | tail -24
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py sub_v102.py unpooler:33 unpooler:100 router:33 router:100 router:129 router:200 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -20
