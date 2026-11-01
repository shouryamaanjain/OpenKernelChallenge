#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v365k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q365_tests.log
echo DONE >> dev/q365_tests.log
for f in sub_v365k.py sub_v365k0.py sub_v365k.py sub_v365k0.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 6,7 12 2>&1 | grep -E "^==|wgemm|bnd4|moe_k|Trace|rror" | cut -c1-110
done > dev/q365_kprof.log 2>&1
echo DONE >> dev/q365_kprof.log
