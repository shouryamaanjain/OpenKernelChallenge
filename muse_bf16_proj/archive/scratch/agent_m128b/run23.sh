#!/bin/bash
# run23: pooler m=128 with S=4 (2 cluster pairs + FP32 global staging exchange), CH2 + ST + LF; unpooler S=2 regression
cd /work/muse_bf16_proj
SPECS="pooler:128:4:3:4:134610944 pooler:128:4:3:4:134610954 pooler:128:4:3:4:134610960 pooler:100:4:3:4:134610944 unpooler:128:4:3:2:134610944"
TL=1 REPS=41 ROUNDS=5 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
