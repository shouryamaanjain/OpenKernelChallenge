#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v372a.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/q372_tests.log
echo DONE >> dev/q372_tests.log
for r in 1 2; do for v in k a o; do
  echo "=== $v r$r"
  python3 dev/kprof.py sub_v372$v.py 1,3,5 12 2>&1 | grep -E "^==|attn|A7|_launch|Trace|Error" | cut -c1-110
done; done > dev/q372_kprof.log 2>&1
echo DONE >> dev/q372_kprof.log
