#!/bin/bash
cd /work/muse_bf16_proj
run() { flock /work/.gpu.lock timeout 600 python scratch/runs34/one_router2.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback|Killed' | tail -5; }
run scratch/runs34/sub_v166.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 641)"
run scratch/runs34/sub_v166.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 4737)"
run scratch/runs34/sub_v166.py 256 "('rtzy', 2, 8, 6, 2, 3, 1, 0, 4737)"
echo ISO_DONE
