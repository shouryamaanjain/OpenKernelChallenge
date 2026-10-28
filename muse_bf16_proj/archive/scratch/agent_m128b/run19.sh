#!/bin/bash
# run19: LF (W LDS during the wgmma issue, double-buffered raw) and LF+RQ (escape records in registers), CH2 (4,3)+ST and
# CH1 (6,7)+ST: exactness, per-CTA loop cycles, timing
cd /work/muse_bf16_proj
P=unpooler:128:4:3:2
Q=unpooler:128:6:7:2
SPECS="$P:134610944 $P:403046400 $P:134610954 $P:403046410 $P:393226 $P:393482 $P:403046666 $Q:402784256 $Q:402784266 $Q:131082"
TL=1 REPS=31 ROUNDS=5 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $SPECS
