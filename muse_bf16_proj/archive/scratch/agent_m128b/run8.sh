#!/bin/bash
# run8: direct stores (DS 65536) vs TMA store epilogue, ECLK breakdown + plain timing
cd /work/muse_bf16_proj
P=unpooler:128:7:6:2
TL=1 REPS=21 ROUNDS=3 NOCUBLAS=1 WQXFLAGS=-DWQX_ECLK timeout 1500 python scratch/agent_m128b/wqxtest.py $P:0 $P:65536 $P:10 $P:65546
echo "=== no ECLK"
REPS=41 ROUNDS=7 NOCUBLAS=1 timeout 1500 python scratch/agent_m128b/wqxtest.py $P:0 $P:65536 $P:10 $P:65546 $P:16 $P:65552
