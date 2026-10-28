#!/bin/bash
# run1: first wqy build: unpooler / o m=256, S=2: dedicated receive (5,3) vs AL (7,4); compute-only (+10), memory-only (+5)
cd /work/muse_bf16_proj
U=unpooler:256
O=o:256
TL=1 LT=1 REPS=31 ROUNDS=5 timeout 1500 python scratch/agent_m256/wqytest.py $U:5:3:2:0 $U:7:4:2:65536 $U:5:3:2:10 $U:7:4:2:65546 $U:5:3:2:5 $U:7:4:2:65541 $O:5:3:2:0 $O:7:4:2:65536
