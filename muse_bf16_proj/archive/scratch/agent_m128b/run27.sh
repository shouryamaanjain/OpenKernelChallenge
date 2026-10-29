#!/bin/bash
# run27: pooler S=4 LL epilogue breakdown (ECLK + timeline stamps)
cd /work/muse_bf16_proj
TL=1 REPS=11 ROUNDS=3 NOCUBLAS=1 WQXFLAGS=-DWQX_ECLK timeout 1500 python scratch/agent_m128b/wqxtest.py pooler:128:4:3:4:134610944 pooler:128:4:3:4:134610954
