#!/bin/bash
# run20: XM (x sub-boxes from 3 issuing warps) with CH2 + ST + LF: exactness (m 128 / 100 / 33), full, memory-only, x-only
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
SPECS="$P:134610944 $P:671481856 $P:134610949 $P:671481861 $P:134610957 $P:671481869 unpooler:100:4:3:2:671481856 unpooler:33:4:3:2:671481856"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
