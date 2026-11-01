#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do for v in sub_v375h sub_b7a1 sub_b7a2 sub_b7a3; do
  echo "=== $v r$r"
  python3 dev/kprof.py $v.py 10,8 12 2>&1 | grep -E "^==|bnd7|Trace|Error" | cut -c1-110
done; done > dev/qb7.log 2>&1
echo DONE >> dev/qb7.log
