#!/bin/bash
# run13: EV (mask shift + warp vote escape test) vs mask test, CH=2 (4,3) + ST
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
SPECS="$P:2490368 $P:2490378 $P:393226 $P:393482"
TL=1 REPS=41 ROUNDS=7 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
