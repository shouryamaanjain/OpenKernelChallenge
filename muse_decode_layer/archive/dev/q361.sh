#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v361k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q361_tests.log
echo DONE >> dev/q361_tests.log
for f in sub_v361k.py sub_v361k0.py sub_v361k.py sub_v361k0.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 4,8,10,11 12 2>&1 | grep -E "^==|lfin|moe_fused|nvjet_sm90_tst_128x128|wqx|Trace|rror" | cut -c1-110
done > dev/q361_kprof.log 2>&1
echo DONE >> dev/q361_kprof.log
