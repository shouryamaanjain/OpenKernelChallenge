#!/bin/bash
# run6: first wqq build, qkv m=128, S = 7 (126 CTAs): PLAIN vs LL reduction, diagnostics; dg (production) + cuBLAS
cd /work/muse_bf16_proj
Q=qkv_gate:128
TL=1 REPS=31 ROUNDS=5 WQQFLAGS=-DWQQ_ECLK timeout 2400 python scratch/agent_m256/wqqtest.py $Q:8:6:128:7:0 $Q:8:6:128:7:4096 $Q:8:6:128:7:10 $Q:8:6:128:7:5 $Q:8:6:128:7:16 dg:qkv_gate:128:128:80:4:107
