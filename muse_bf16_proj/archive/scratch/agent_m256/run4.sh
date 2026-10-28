#!/bin/bash
# run4: v2 (LF loop) non-AT vs AT tails d = 2 / 4 / 6; ECLK + TL; compute-only for d = 4
cd /work/muse_bf16_proj
U=unpooler:256
TL=1 NOCUBLAS=1 REPS=21 ROUNDS=3 WQYFLAGS=-DWQY_ECLK timeout 1500 python scratch/agent_m256/wqytest.py $U:5:3:2:0 $U:5:3:2:4096:2 $U:5:3:2:4096:4 $U:5:3:2:4096:6 $U:5:3:2:10 $U:5:3:2:4106:4
echo "=== no ECLK"
LT=1 REPS=31 ROUNDS=5 timeout 1500 python scratch/agent_m256/wqytest.py $U:5:3:2:0 $U:5:3:2:4096:2 $U:5:3:2:4096:4 $U:5:3:2:4096:6 $U:5:3:2:10 $U:5:3:2:4106:4
