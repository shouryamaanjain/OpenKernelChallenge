#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v375h.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/q375_tests.log
echo DONE >> dev/q375_tests.log
for r in 1 2; do for v in v375h v374h; do
  echo "=== $v r$r"
  python3 dev/kprof.py sub_$v.py 0,3,8 12 2>&1 | grep -E "^==|attn|Trace|Error" | cut -c1-110
done; done > dev/q375_kprof.log 2>&1
echo DONE >> dev/q375_kprof.log
