#!/bin/bash
# run7: token split (TS, 65536; DP3 131072) vs the current best, full + compute-only (H100)
cd /work/muse_bf16_proj
SPECS="unpooler:128:7:6:2:2:39136 unpooler:128:7:6:2:2:39146 unpooler:128:7:6:2:2:104544 unpooler:128:7:6:2:2:104554 unpooler:128:7:6:2:2:235616 unpooler:128:7:6:2:2:235626 pooler:128:8:5:2:4:39136:3 pooler:128:8:5:2:4:104544 pooler:128:8:5:2:4:104554"
TL=1 REPS=31 ROUNDS=5 WQ='unpooler:128:128:1:1:12:8:1:4;unpooler:128:128:1:1:12:8:1:4:10;pooler:128:128:1:2:12:8:1:4' timeout 3600 python scratch/agent_m128/wqgtest.py $SPECS > scratch/agent_m128/run7.log 2>&1
