#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/pp/build_ext.py scratch/runs34/exp57.py 2>&1 | tail -1
run() { flock /work/.gpu.lock timeout 600 python scratch/runs34/one_router3.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback|Killed' | tail -4; echo "rc=$?"; }
run scratch/runs34/exp57.py 32 "('rts', 32, 8, 0, 1152)" 32,25,17
run scratch/runs34/exp57.py 16 "('rts', 16, 8, 0, 1152)" 16,12,9
echo ISO_DONE
P=scratch/runs33/pairtest.py
timeout 900 python $P scratch/runs34/exp57.py router:32 "decode 32" "('rts', 32, 8, 0, 128)" "('rts', 32, 8, 0, 1152)" 2>&1 | tail -3
timeout 900 python $P scratch/runs34/exp57.py router:16 "decode 16" "('rrt', 16, 8, 2820)" "('rts', 16, 8, 0, 1152)" 2>&1 | tail -3
echo PAIR_DONE
