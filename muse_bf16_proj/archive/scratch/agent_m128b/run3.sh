#!/bin/bash
# run3: escape successor flag + clock64 stage sums (WQX_CLK build: timing lines perturbed) for compute-only / full / NOWAIT
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
SPECS="$P:0 $P:10 $P:266 $P:298 $P:42 $P:5"
TL=1 REPS=21 ROUNDS=3 NOCUBLAS=1 WQXFLAGS=-DWQX_CLK timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
echo "=== no CLK"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
