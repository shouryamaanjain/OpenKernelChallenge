#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v351tk.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace|sk2" | cut -c1-200 > dev/q351_tests.log
echo TESTS_DONE >> dev/q351_tests.log
for f in sub_v351tk.py sub_v351t.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 2,3,4,5 12 2>&1 | grep -E "^==|^ +[0-9]+ start|rror|Trace" | cut -c1-120
done > dev/q351_kprof.log 2>&1
echo DONE >> dev/q351_kprof.log
