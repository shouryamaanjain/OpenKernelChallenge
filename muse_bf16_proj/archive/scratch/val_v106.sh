#!/bin/bash
cd /work/muse_bf16_proj
echo "== tests"; timeout 1500 python /work/harness/run.py /work/muse_bf16_proj sub_v106.py --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|-> " | tail -40
echo "== candcheck router,o,pooler"; ONLY=router,o timeout 1500 python scratch/pp/candcheck.py sub_v106.py 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -20
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py sub_v106.py pooler:100 pooler:129 o:33 o:31 router:9 router:17 router:33 router:100 router:200 unpooler:100 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -24
