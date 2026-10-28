#!/bin/bash
# run5: interleaved decode (IL 8192) UB=1/2 vs non-interleaved: full (exact) / compute-only / NOWAIT no patch
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
SPECS="$P:0 $P:8192 $P:12288 $P:10 $P:8202 $P:12298 $P:4106 $P:298 $P:8490 $P:12586"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
