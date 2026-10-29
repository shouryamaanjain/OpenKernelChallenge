#!/bin/bash
cd /work/muse_bf16_proj
echo "== tests"; timeout 1500 python /work/harness/run.py /work/muse_bf16_proj sub_v104.py --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror" | tail -12
echo "== candcheck m=32 layers"; ONLY=pooler,unpooler,qkv_gate timeout 1500 python scratch/pp/candcheck.py sub_v104.py 2>&1 | grep -E "m=32|FAIL|bad|BAD|rror|skipped" | tail -30
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py sub_v104.py pooler:33 unpooler:33 qkv_gate:33 pooler:31 unpooler:30 qkv_gate:40 2>&1 | grep -E "PASS|FAIL|bad|rror" | tail -20
