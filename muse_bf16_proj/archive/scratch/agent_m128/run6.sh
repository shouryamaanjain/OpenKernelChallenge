#!/bin/bash
# run6: per-CTA timeline dumps for imbalance analysis (wqg S=2 / S=4 full + compute-only, wq reference)
cd /work/muse_bf16_proj
mkdir -p scratch/agent_m128/tl6
SPECS="unpooler:128:7:6:2:2:39136 unpooler:128:7:6:2:2:39146 unpooler:128:4:5:2:2:47328 pooler:128:8:5:2:4:39392"
DUMPTL=scratch/agent_m128/tl6/d TL=1 REPS=11 ROUNDS=2 WQ='unpooler:128:128:1:1:12:8:1:4' timeout 3600 python scratch/agent_m128/wqgtest.py $SPECS > scratch/agent_m128/run6.log 2>&1
