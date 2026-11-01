#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v366k2.py --no-bench 2>&1 | grep -E "PASS|FAIL|rror|prepare|Trace" | cut -c1-160 > dev/q366_tests.log
echo DONE >> dev/q366_tests.log
for r in 1 2; do for v in 0 2; do
  echo "=== v$v r$r"
  python3 dev/kprof.py sub_v366k$v.py 0,2,4 12 2>&1 | grep -E "^==|wgemmc|bnd4_kernel<1, false, false>|Trace|rror" | cut -c1-110
done; done > dev/q366_kprof.log 2>&1
echo DONE >> dev/q366_kprof.log
