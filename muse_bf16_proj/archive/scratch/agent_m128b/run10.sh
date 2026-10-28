#!/bin/bash
# run10: chunked slots CH=2 (262144) + ST epilogue (131072): exactness, full, compute-only, no-patch, NOWAIT
cd /work/muse_bf16_proj
P=unpooler:128
SPECS="$P:7:6:2:131072 $P:3:3:2:393216 $P:4:3:2:393216 $P:7:6:2:131082 $P:3:3:2:393226 $P:4:3:2:393226 $P:7:6:2:131338 $P:4:3:2:393482 $P:7:6:2:131370 $P:4:3:2:393514"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
