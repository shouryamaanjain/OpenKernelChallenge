#!/bin/bash
# extended robustness: every benchmark and test case x 300 fresh inputs, then judge_local nearby shapes with checks
cd /work/muse_moe_w4a16
f=$1
for c in 0 1 2 3 4 5 -1 -2 -3 -4 -5; do echo "== freshstress $f case $c x300"; flock /work/.gpu.lock timeout 1500 python3 tools/freshstress.py $f $c 300 2>&1 | tail -1; done
echo "== nearby shapes with checks"; timeout 2400 python3 tools/judge_local.py --no-base --reps 20 --check-every 2 --only 999 --extra-bs 2,3,5,9,12,20,24,33,48,64,96,160,192,320,384,385,512 $f 2>&1 | grep -E "CHECK FAIL|nearby|rror" | tail -20
echo "== all done $(date -u +%H:%M)"
