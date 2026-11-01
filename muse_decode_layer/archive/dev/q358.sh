#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v358k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q358_tests.log
echo DONE >> dev/q358_tests.log
for f in sub_v358k.py sub_v358k0.py sub_v358k.py sub_v358k0.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 2,3,4,5 12 2>&1 | grep -E "^==|bnd" | cut -c1-110
done > dev/q358_kprof.log 2>&1
echo DONE >> dev/q358_kprof.log
