#!/bin/bash
# run5: chunked W (GW 2/4), remote piece by bulk copy (RB), direct BF16 stores (DS), skew with fixed owners
cd /work/muse_bf16_proj
U=unpooler:128; P=pooler:128; Q=qkv_gate:128
SPECS="$U:8:5:2:2:6336 $U:7:6:2:2:6336 $U:7:6:2:2:39136 $U:4:5:2:2:47328 $U:2:5:2:2:55520 $U:3:6:2:2:47328 $U:7:6:2:2:39146 $U:4:5:2:2:47338
$P:8:5:2:4:6336 $P:8:5:2:4:6336:3 $P:8:5:2:4:39136 $P:8:5:2:4:39136:3 $P:2:5:2:4:55520 $P:4:5:2:4:47328 $P:4:5:2:4:47328:2 $P:8:5:2:4:39392 $P:8:5:2:4:39146 $P:8:5:2:4:39402
$Q:8:5:2:7:6336 $Q:8:5:2:7:6336:2 $Q:8:5:2:7:39136 $Q:8:5:2:7:39136:2 $Q:4:5:2:7:47328 $Q:4:5:2:7:47328:1 $Q:8:5:2:7:39392 $Q:8:5:2:7:39146 $Q:8:5:2:7:39402"
TL=1 REPS=31 ROUNDS=5 timeout 5400 python scratch/agent_m128/wqgtest.py $SPECS > scratch/agent_m128/run5.log 2>&1
