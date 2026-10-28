#!/bin/bash
# run6: barrier-cost bisection (UB=1): compute-only (10) vs no full waits (10|16384) vs NOWAIT (298) vs NOWAIT+probes (298|32768)
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
SPECS="$P:10 $P:16394 $P:16650 $P:266 $P:298 $P:33066 $P:0"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
