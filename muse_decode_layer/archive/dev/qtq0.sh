#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do for v in sub_tq0 sub_v375h; do
  echo "=== $v r$r"
  python3 dev/kprof.py $v.py 11 12 2>&1 | grep -E "^==|^    [0-3] |Trace|Error" | cut -c1-110
done; done > dev/qtq0.log 2>&1
echo DONE >> dev/qtq0.log
