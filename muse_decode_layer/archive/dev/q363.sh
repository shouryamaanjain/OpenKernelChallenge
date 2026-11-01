#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v363k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q363_tests.log
echo DONE >> dev/q363_tests.log
for f in sub_v363k.py sub_v363k0.py sub_v363k.py sub_v363k0.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 4,8,10 12 2>&1 | grep -E "^==|lfin|moe_fused|Trace|rror" | cut -c1-110
done > dev/q363_kprof.log 2>&1
echo DONE >> dev/q363_kprof.log
