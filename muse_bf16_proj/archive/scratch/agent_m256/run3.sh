#!/bin/bash
# run3: st.async vs BK (bulk DSMEM) exchange, ECLK stage clocks; full + compute-only; then plain timing
cd /work/muse_bf16_proj
U=unpooler:256
TL=1 NOCUBLAS=1 REPS=21 ROUNDS=3 WQYFLAGS=-DWQY_ECLK timeout 1500 python scratch/agent_m256/wqytest.py $U:5:3:2:0 $U:5:3:2:524288 $U:5:3:2:10 $U:5:3:2:524298
echo "=== no ECLK"
NOCUBLAS=1 REPS=31 ROUNDS=5 timeout 1500 python scratch/agent_m256/wqytest.py $U:5:3:2:0 $U:5:3:2:524288 $U:5:3:2:10 $U:5:3:2:524298 o:256:5:3:2:0 o:256:5:3:2:524288
