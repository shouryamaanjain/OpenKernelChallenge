#!/bin/bash
# run14: EQ (2-deep record queue) and EQ+EV vs plain, CH=2 (4,3) + ST: full (exact) / compute-only
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
SPECS="$P:4587520 $P:6684672 $P:4587530 $P:6684682 $P:393226 $P:393482"
TL=1 REPS=41 ROUNDS=7 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
