#!/bin/bash
cd /work/muse_bf16_proj
run() { flock /work/.gpu.lock timeout 600 python scratch/runs34/one_router.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback|Killed' | tail -4; echo "rc=$?"; }
run scratch/runs34/sub_v166.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 4737)"
run scratch/runs34/sub_v166.py 256 "('rtzy', 2, 8, 6, 2, 3, 1, 0, 4737)"
run scratch/runs34/sub_v166.py 128 "('rtzy', 1, 8, 8, 1, 3, 1, 0, 4737)"
run scratch/runs34/sub_v166.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 641)"
echo ISO_DONE
