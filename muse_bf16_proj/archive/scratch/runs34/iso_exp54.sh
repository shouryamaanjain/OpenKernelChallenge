#!/bin/bash
# exp54 (paced TL router twins): precompile without the GPU lock, then one isolation process per new candidate
cd /work/muse_bf16_proj
timeout 1200 python -c "
import importlib.util, sys
sys.path.insert(0, '/work/muse_bf16_proj')
spec = importlib.util.spec_from_file_location('m', 'scratch/runs34/exp54.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M._get_ext(); print('BUILD_OK')
" 2>&1 | grep -E "BUILD_OK|rror" | tail -3
run() { flock /work/.gpu.lock timeout 600 python scratch/runs34/one_router2.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback|Killed' | tail -4; echo "rc=$?"; }
run scratch/runs34/exp54.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 12929)"
run scratch/runs34/exp54.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 21121)"
run scratch/runs34/exp54.py 256 "('rtzy', 2, 8, 7, 2, 3, 1, 0, 29313)"
run scratch/runs34/exp54.py 128 "('rtzy', 1, 8, 8, 1, 3, 1, 0, 21121)"
run scratch/runs34/exp54.py 128 "('rtzy', 1, 8, 8, 1, 3, 1, 0, 29313)"
echo ISO_DONE
