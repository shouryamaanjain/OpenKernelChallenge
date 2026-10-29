#!/bin/bash
# run5: ROT (per-row-tile K rotation) and plain launches (NOCL, diagnostics) vs x sharing; unpooler m=256
cd /work/muse_bf16_proj
U=unpooler:256
TL=1 NOCUBLAS=1 REPS=31 ROUNDS=5 timeout 2000 python scratch/agent_m256/wqytest.py \
  $U:5:3:2:0:0:1 $U:5:3:2:0:0:8 $U:5:3:2:0:0:16 \
  $U:5:3:2:13:0:1 $U:5:3:2:13:0:8 $U:5:3:2:13:0:16 \
  $U:5:3:2:29:0:1 $U:5:3:2:16413:0:1 $U:5:3:2:16413:0:8 \
  $U:5:3:2:5:0:1 $U:5:3:2:5:0:8 $U:5:3:2:10:0:1
