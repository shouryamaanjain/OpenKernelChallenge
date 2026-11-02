#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_final15.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/qf15_tests.log
echo DONE >> dev/qf15_tests.log
MUSE_LT_SEARCH=0 timeout 3000 python3 dev/robust_sweep.py sub_final15.py 2>&1 | grep -vE "^\s*$" | cut -c1-200 > dev/qf15_sweep.log
echo DONE >> dev/qf15_sweep.log
MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 2400 python3 dev/seed_robust.py sub_final15.py 21,22,23,24 2>&1 | grep -E "PASS|FAIL|rror|Trace" | cut -c1-200 > dev/qf15_seeds.log
echo DONE >> dev/qf15_seeds.log
