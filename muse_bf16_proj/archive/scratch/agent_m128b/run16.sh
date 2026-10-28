#!/bin/bash
# run16: per-CTA loop cycles (clock64) for compute-only escape-patch variants, CH2 (4,3) + ST
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
SPECS="$P:393482 $P:393226 $P:917514 $P:2490378 $P:4587530 $P:6684682 $P:393514"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
