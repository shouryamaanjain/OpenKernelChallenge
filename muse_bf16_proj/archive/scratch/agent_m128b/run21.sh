#!/bin/bash
# run21: pipelined receive (PR) vs current epilogue, CH2 + ST + LF (4,3): ECLK breakdown, exactness, timing
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
TL=1 REPS=21 ROUNDS=3 NOCUBLAS=1 WQXFLAGS=-DWQX_ECLK timeout 1500 python scratch/agent_m128b/wqxtest.py $P:134610944 $P:1208352768 $P:134610954 $P:1208352778
echo "=== no ECLK"
TL=1 REPS=41 ROUNDS=7 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $P:134610944 $P:1208352768 $P:134610954 $P:1208352778 unpooler:100:4:3:2:1208352768
