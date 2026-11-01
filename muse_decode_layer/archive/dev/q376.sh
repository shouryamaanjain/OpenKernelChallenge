#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v376h.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/q376_tests.log
echo DONE >> dev/q376_tests.log
for r in 1 2; do for v in sub_v376h sub_v376h0; do
  echo "=== $v r$r"
  python3 dev/kprof.py $v.py 10,8,11 12 2>&1 | grep -E "^==|bnd7|Trace|Error" | cut -c1-110
done; done > dev/q376_kprof.log 2>&1
echo DONE >> dev/q376_kprof.log
