#!/bin/bash
# run22: LF with the W wait after the commit (first group needs only W chunk 0): exactness, loop cycles, first, timing
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
SPECS="$P:134610944 $P:134610954 $P:393216 $P:393226"
TL=1 REPS=41 ROUNDS=7 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
