#!/bin/bash
# run12b: brx.idx jump-table escape patch (JT 524288) vs predicated, CH=2 (4,3) + ST
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
SPECS="$P:393216 $P:917504 $P:393226 $P:917514 $P:393482"
TL=1 REPS=41 ROUNDS=7 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
