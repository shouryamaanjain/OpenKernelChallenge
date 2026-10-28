#!/bin/bash
# run9: stmatrix tile in an old W slot (ST 131072) + prefetched omap vs current epilogue
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
TL=1 REPS=21 ROUNDS=3 NOCUBLAS=1 WQXFLAGS=-DWQX_ECLK timeout 1500 python scratch/agent_m128b/wqxtest.py $P:0 $P:131072 $P:10 $P:131082
echo "=== no ECLK"
REPS=41 ROUNDS=7 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $P:0 $P:131072 $P:10 $P:131082
