#!/usr/bin/env bash
# b98 queue 97r, part 1 (run inside rig/gpu_slot.sh): the two recordings of the redone step 5 (research/b98/mem_lib_q.sh):
# snap-PL9q9 (by expert from 2,048 = judge 8,192) and snap-PL9q11c (1,024 = judge 4,096), quarter scale, -e128h64bl
# (the judge's NVFP4 kernel path, BF16 experts in the last layer, lending on). The replays run in part 2 (queue_pl97s.sh) after the CPU trace checks.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
source /home/ubuntu/okc-work/serving/research/b98/mem_lib_q.sh
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
st "pl97r-1 $(record_q qq9D /work/serving/snap-PL9q9 2048)"
st "pl97r-2 $(record_q qq11cD /work/serving/snap-PL9q11c 1024)"
st "queue pl97r [b98] done"
