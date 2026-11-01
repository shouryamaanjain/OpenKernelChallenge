#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_final7.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q356_tests.log
echo DONE >> dev/q356_tests.log
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab144.py --no-bench > dev/q144.log 2>&1
echo DONE >> dev/q144.log
python3 dev/robust_sweep.py sub_v356k.py > dev/q356_sweep.log 2>&1
echo DONE >> dev/q356_sweep.log
MUSE_LT_SEARCH=0 python3 dev/seed_robust.py sub_v356k.py 1,7,12345,99991,31337,2024 > dev/q356_seeds.log 2>&1
echo DONE >> dev/q356_seeds.log
