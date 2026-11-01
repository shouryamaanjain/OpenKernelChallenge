#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v368k2.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q368_tests.log
echo DONE >> dev/q368_tests.log
for r in 1 2; do for v in k2 k0; do
  echo "=== $v r$r"
  python3 dev/kprof.py sub_v368$v.py 0,2,4 12 2>&1 | grep -E "^==|wgemmc|bnd4_kernel<1, false, false>|Trace|rror" | cut -c1-110
done; done > dev/q368_kprof.log 2>&1
echo DONE >> dev/q368_kprof.log
