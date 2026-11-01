#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v377h.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/q377_tests.log
echo DONE >> dev/q377_tests.log
for r in 1 2; do for v in sub_v377h sub_v376h; do
  echo "=== $v r$r"
  python3 dev/kprof.py $v.py 10,8,4 12 2>&1 | grep -E "^==|moe_fused|lfin|Trace|Error" | cut -c1-110
done; done > dev/q377_kprof.log 2>&1
echo DONE >> dev/q377_kprof.log
