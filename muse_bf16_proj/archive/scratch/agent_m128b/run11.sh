#!/bin/bash
# run11: warp-uniform escape mask (CH=2 + ST): full / compute-only / compute-only no patch
cd /work/muse_bf16_proj
P=unpooler:128
SPECS="$P:3:3:2:393216 $P:4:3:2:393216 $P:2:4:2:393216 $P:4:3:2:393226 $P:3:3:2:393226 $P:4:3:2:393482 $P:6:7:2:131072 $P:6:7:2:131082"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
