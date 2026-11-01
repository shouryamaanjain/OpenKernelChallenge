#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v379h.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/q379_tests.log
echo DONE >> dev/q379_tests.log
for r in 1 2; do for v in sub_v379h sub_v379h0; do
  echo "=== $v r$r"
  python3 dev/kprof.py $v.py 10,8,11 12 2>&1 | grep -E "^==|bnd7|l2warm|nvjet|Trace|Error" | cut -c1-110
done; done > dev/q379_kprof.log 2>&1
echo DONE >> dev/q379_kprof.log
