#!/bin/bash
# run7: epilogue clock64 breakdown (WQX_ECLK) for full / compute-only (UB=1)
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
TL=1 REPS=21 ROUNDS=3 NOCUBLAS=1 WQXFLAGS=-DWQX_ECLK timeout 1500 python scratch/agent_m128b/wqxtest.py $P:0 $P:10
