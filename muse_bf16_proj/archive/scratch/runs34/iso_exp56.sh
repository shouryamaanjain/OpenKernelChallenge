#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/pp/build_ext.py scratch/runs34/exp56.py 2>&1 | tail -1
run() { flock /work/.gpu.lock timeout 600 python scratch/runs34/one_router2.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback|Killed' | tail -4; echo "rc=$?"; }
run scratch/runs34/exp56.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 37505)"
run scratch/runs34/exp56.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 53889)"
run scratch/runs34/exp56.py 256 "('rtzy', 2, 8, 6, 2, 3, 1, 0, 37505)"
run scratch/runs34/exp56.py 128 "('rtzy', 1, 8, 8, 1, 3, 1, 0, 37505)"
run scratch/runs34/exp56.py 128 "('rtzy', 1, 8, 8, 1, 3, 1, 0, 53889)"
echo ISO_DONE
timeout 900 python scratch/runs34/rtzy_tle_tl.py 2>&1 | grep -E 'm=|rror' | tail -12
echo TL_DONE
