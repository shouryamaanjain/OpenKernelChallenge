#!/usr/bin/env bash
# gpu-frontier kernel benches (run INSIDE rig/gpu_slot.sh; no server, one process at a time; ~5-8 min):
#   1. va_pool_bench.py: verify attention per decode step (16 full + 46 sliding layers) at B = 1 / 4 / 16 / 22 / 32
#      requests with T = B tiles (today) and T = 1.25 / 1.28 / 1.5 B tiles (row pooling), contexts 74-80K, tree-cand26 (verify attention identical to cand27)
#   2. rig/bench/experts_decode_real.py: the expert op at ONE judge rank's routes (recorded real routing, 32 local of
#      256 experts) for 8 / 32 / 64 / 128 / 256 tokens (decode routing) and 753 tokens (prompt routing), tree-cand26
set -uo pipefail
S=/home/ubuntu/okc-work/serving; D=$S/research/b127/gpu-frontier; CD=/work/serving/research/b127/gpu-frontier
T27=/work/serving/research/b127/assembler/tree-cand27; T26=/work/serving/research/b119/tree-cand26
st() { echo "$(date -u +%T) gpu-frontier: $1" >> $S/research/b127/STATUS.md; }
cd $S/rig && ./ctl.sh stop > /dev/null 2>&1
t0=$(date +%s)
timeout 420 docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T26/python python $CD/va_pool_bench.py" > $D/va_pool.out 2>&1
echo "va_pool exit $? after $(( $(date +%s) - t0 ))s"; tail -25 $D/va_pool.out | cut -c1-220
t1=$(date +%s)
timeout 300 docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T26/python python /work/serving/rig/bench/experts_decode_real.py --tokens 8,32,64,128,256 --windows 20" > $D/experts_decode.out 2>&1
echo "experts decode exit $? after $(( $(date +%s) - t1 ))s"; tail -6 $D/experts_decode.out | cut -c1-400
t2=$(date +%s)
timeout 240 docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T26/python python /work/serving/rig/bench/experts_decode_real.py --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy --tokens 753 --windows 10 --calls 8 --reps 4" > $D/experts_prompt.out 2>&1
echo "experts prompt exit $? after $(( $(date +%s) - t2 ))s"; tail -3 $D/experts_prompt.out | cut -c1-400
st "kernel benches done ($(( $(date +%s) - t0 ))s): va_pool.out, experts_decode.out, experts_prompt.out"
