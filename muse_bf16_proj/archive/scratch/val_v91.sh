#!/bin/bash
# validate sub_v91.py: judge tests (no bench), candidate exactness, off-bucket router / big-m shapes
cd /work/muse_bf16_proj
echo "== tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj sub_v91.py --no-bench 2>&1 | grep -v "^\s*$" | tail -15
echo "== candcheck"; timeout 900 python scratch/pp/candcheck.py sub_v91.py 2>&1 | grep -E "FAIL|bad|rtx" | tail -20
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py sub_v91.py router:33 router:64 router:100 router:127 router:128 router:129 router:200 router:255 router:256 qkv_gate:100 pooler:129 2>&1 | tail -25
