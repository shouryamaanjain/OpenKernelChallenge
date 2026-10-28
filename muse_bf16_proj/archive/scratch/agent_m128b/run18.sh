#!/bin/bash
# run18: is the escape cost structural? compute-only with records ignored (patch code present, never fires)
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
SPECS="$P:67502090 $P:393226 $P:393482 $P:69599242"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
