#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v359k.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q359_tests.log
echo DONE >> dev/q359_tests.log
for f in sub_v359k.py sub_v359k0.py sub_v359k.py sub_v359k0.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 0,1 12 2>&1 | grep -E "^==|moe|d1k|m8|wgemm|bnd4|rror|Trace" | cut -c1-110
done > dev/q359_kprof.log 2>&1
echo DONE >> dev/q359_kprof.log
