#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v353k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q353_tests.log
echo TESTS_DONE >> dev/q353_tests.log
for f in sub_v353k.py sub_v352k.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 2,4 12 2>&1 | grep -E "^==|^ +[0-9]+ start|rror|Trace" | cut -c1-120
done > dev/q353_kprof.log 2>&1
echo DONE >> dev/q353_kprof.log
