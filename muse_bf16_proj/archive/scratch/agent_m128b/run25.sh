#!/bin/bash
# run25: pooler S=4 LL exchange (exactness incl. m=100, ECLK breakdown, timing vs cuBLAS) + unpooler S=2 regression
cd /work/muse_bf16_proj
TL=1 REPS=11 ROUNDS=3 NOCUBLAS=1 WQXFLAGS=-DWQX_ECLK timeout 1500 python scratch/agent_m128b/wqxtest.py pooler:128:4:3:4:134610944 pooler:128:4:3:4:134610954
echo "=== no ECLK"
TL=1 REPS=41 ROUNDS=5 timeout 1500 python scratch/agent_m128b/wqxtest.py pooler:128:4:3:4:134610944 pooler:128:4:3:4:134610954 pooler:100:4:3:4:134610944 unpooler:128:4:3:2:134610944
