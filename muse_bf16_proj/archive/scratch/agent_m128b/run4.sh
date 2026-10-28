#!/bin/bash
# run4: incremental ring state + escape successor flag; UB=1 vs UB=2 (4096): full / compute-only / no patch / NOWAIT
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
SPECS="$P:0 $P:4096 $P:10 $P:4106 $P:266 $P:4362 $P:298 $P:4394 $P:42 $P:4138 $P:5 $P:4101"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
