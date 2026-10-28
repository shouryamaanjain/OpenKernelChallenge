#!/bin/bash
# run2: wqx loop v2 (wait<1> pipeline + early test_wait probes) vs old loop (1024) / no probes (2048); compute-only ladder
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
SPECS="$P:0 $P:1024 $P:2048 $P:10 $P:1034 $P:2058 $P:5 $P:366 $P:302 $P:298 $P:42"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
