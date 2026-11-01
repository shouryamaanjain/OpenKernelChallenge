#!/bin/bash
# v360 (D1K at T = 1, moe8 dropped) validation: 13 tests, decode 1 s/f x 8 seeds (eager + graph), 4 held-out weight seeds
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v360k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q360_tests.log
echo DONE >> dev/q360_tests.log
MUSE_LT_SEARCH=0 python3 dev/check_shapes.py sub_v360k.py "decode 1:sliding,decode 1:full" 8 2>&1 | grep -vE "^\s*$" | cut -c1-200 > dev/q360_chk.log
echo DONE >> dev/q360_chk.log
MUSE_LT_SEARCH=0 flock /work/.gpu.lock python3 dev/seed_robust.py sub_v360k.py 11,12,13,14 2>&1 | grep -E "PASS|FAIL|rror|Trace" | cut -c1-200 > dev/q360_seeds.log
echo DONE >> dev/q360_seeds.log
