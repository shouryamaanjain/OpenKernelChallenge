#!/bin/bash
# run2: epilogue stage clocks (ECLK) + SM clock: full and compute-only, (5,3) dedicated receive
cd /work/muse_bf16_proj
U=unpooler:256
TL=1 NOCUBLAS=1 REPS=21 ROUNDS=3 WQYFLAGS=-DWQY_ECLK timeout 1500 python scratch/agent_m256/wqytest.py $U:5:3:2:0 $U:5:3:2:10 $U:5:3:2:16 $U:5:3:2:26
