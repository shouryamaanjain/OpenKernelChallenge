#!/bin/bash
# run15: DSW (per-warp 16 B stores of the stmatrix tile) vs TMA store, CH2 (4,3) + ST; ECLK breakdown then plain timing
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
TL=1 REPS=21 ROUNDS=3 NOCUBLAS=1 WQXFLAGS=-DWQX_ECLK timeout 1500 python scratch/agent_m128b/wqxtest.py $P:393216 $P:17170432 $P:393226 $P:17170442
echo "=== no ECLK"
REPS=41 ROUNDS=7 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $P:393216 $P:17170432 $P:393226 $P:17170442
