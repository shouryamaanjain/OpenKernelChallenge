#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do for v in 0 1 2 3; do
  echo "=== v$v r$r"
  python3 dev/kprof.py sub_pdiag$v.py 0,2,4 12 2>&1 | grep -E "^==|wgemmc|bnd4_kernel<1, false, false>|Trace|rror" | cut -c1-110
done; done > dev/qpdiag.log 2>&1
echo DONE >> dev/qpdiag.log
