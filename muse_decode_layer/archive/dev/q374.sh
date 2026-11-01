#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v374k.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/q374_tests.log
echo DONE >> dev/q374_tests.log
MUSE_LT_SEARCH=0 timeout 3000 python3 dev/robust_sweep.py sub_v374k.py 2>&1 | grep -vE "^\s*$" | cut -c1-200 > dev/q374_sweep.log
echo DONE >> dev/q374_sweep.log
MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 2400 python3 dev/seed_robust.py sub_v374k.py 21,22,23,24 2>&1 | grep -E "PASS|FAIL|rror|Trace" | cut -c1-200 > dev/q374_seeds.log
echo DONE >> dev/q374_seeds.log
