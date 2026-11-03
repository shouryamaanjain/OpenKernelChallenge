#!/bin/bash
# isolation tests (one process per candidate, under the GPU lock) for the v156 / v158 additions
cd /work/muse_bf16_proj
run() { flock /work/.gpu.lock timeout 600 python scratch/runs34/one_cand.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback' | tail -2; }
run scratch/runs34/sub_v156.py o 256 "('lt', 1, (66, 21, 1, 0, 0, 4, 35, 0, 2))"
run scratch/runs34/sub_v156.py unpooler 256 "('lt', 0, (66, 20, 1, 0, 0, 5, 35, 0, 2))"
run scratch/runs34/sub_v158.py o 128 "('og', 128, 1, 1, 9, 1)"
echo ISO_DONE
