#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v352k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q352_tests.log
echo TESTS_DONE >> dev/q352_tests.log
for f in sub_v350k.py sub_v352k.py sub_v350k.py sub_v352k.py; do
  echo "=== $f $(date -u +%H:%M:%S)"
  python3 dev/run_judge.py /work/muse_decode_layer $f --no-tests --sub-only 2>&1 | grep -E "^load" | cut -c1-200
done > dev/q352t.log 2>&1
echo DONE >> dev/q352t.log
python3 dev/robust_sweep.py sub_v352k.py > dev/q352_sweep.log 2>&1
echo DONE >> dev/q352_sweep.log
MUSE_LT_SEARCH=0 python3 dev/seed_robust.py sub_v352k.py 1,7,12345,99991,31337,2024 > dev/q352_seeds.log 2>&1
echo DONE >> dev/q352_seeds.log
