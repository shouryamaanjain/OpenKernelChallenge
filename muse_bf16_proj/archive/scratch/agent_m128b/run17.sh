#!/bin/bash
# run17: converged escape patch (EC 33554432, asm-predicated selects) vs default; loop cycles + timing
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
SPECS="$P:33947648 $P:33947658 $P:393226 $P:393482"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
