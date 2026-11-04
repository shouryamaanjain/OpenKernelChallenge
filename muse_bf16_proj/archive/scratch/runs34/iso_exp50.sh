#!/bin/bash
# isolation tests (one process per candidate, under the GPU lock) for exp50's og CH2 twins (+ the base og picks)
cd /work/muse_bf16_proj
run() { flock /work/.gpu.lock timeout 900 python scratch/runs34/one_cand.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback' | tail -3; }
run scratch/runs34/exp50.py o 128 "('og', 128, 1, 1, 4, 1, 16384)"
run scratch/runs34/exp50.py o 128 "('og', 128, 1, 1, 3, 1, 16384)"
run scratch/runs34/exp50.py o 256 "('og', 256, 1, 1, 2, 1, 16384)"
echo ISO_DONE
