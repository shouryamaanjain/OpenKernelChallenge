#!/bin/bash
# run4: EXE (dedicated remote buffer, no cluster barrier) + options / rings / skew, full and compute-only, all layers
cd /work/muse_bf16_proj
U=unpooler:128; P=pooler:128; Q=qkv_gate:128
SPECS="$U:8:5:2:2:6144 $U:8:5:2:2:6336 $U:7:6:2:2:6336 $U:9:5:2:2:6336 $U:10:4:2:2:6336 $U:8:5:2:2:6154 $U:8:5:2:2:6346
$P:8:5:2:4:6144 $P:8:5:2:4:6336 $P:8:5:2:4:6592 $P:8:5:2:4:6592:2 $P:9:5:2:4:6592 $P:8:5:2:4:6346 $P:8:5:2:4:6602
$Q:8:5:2:7:6144 $Q:8:5:2:7:6336 $Q:8:5:2:7:6592 $Q:8:5:2:7:6592:1 $Q:9:5:2:7:6592 $Q:8:5:2:7:6346 $Q:8:5:2:7:6602"
TL=1 REPS=31 ROUNDS=5 timeout 5400 python scratch/agent_m128/wqgtest.py $SPECS > scratch/agent_m128/run4.log 2>&1
