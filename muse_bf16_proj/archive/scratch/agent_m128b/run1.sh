#!/bin/bash
# run1: wqx correctness + ablation ladder (unpooler m=128, S=2, WS7 XS6) vs wqg (H100)
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
SPECS="$P:0 $P:128 $P:512 $P:640 $P:138 $P:133 $P:144 $P:494 $P:430 $P:426 $P:170"
TL=1 REPS=31 ROUNDS=5 WQG='unpooler:128:7:6:2:2:39136;unpooler:128:7:6:2:2:39146' timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
