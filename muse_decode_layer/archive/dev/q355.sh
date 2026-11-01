#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_final6.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q355_tests.log
echo DONE >> dev/q355_tests.log
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab143.py --no-bench > dev/q143.log 2>&1
echo DONE >> dev/q143.log
python3 dev/robust_sweep.py sub_v355k.py > dev/q355_sweep.log 2>&1
echo DONE >> dev/q355_sweep.log
MUSE_LT_SEARCH=0 python3 dev/seed_robust.py sub_v355k.py 1,7,12345,99991,31337,2024 > dev/q355_seeds.log 2>&1
echo DONE >> dev/q355_seeds.log
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_tl355.py --no-bench > dev/qtl355.log 2>&1
echo DONE >> dev/qtl355.log
