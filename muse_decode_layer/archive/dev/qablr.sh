#!/bin/bash
cd /work/muse_decode_layer
for r in 1 2; do for v in sub_ablr sub_v375h; do
  echo "=== $v r$r"
  python3 dev/kprof.py $v.py 11,9 12 2>&1 | grep -E "^==|^    [01] |Trace|Error" | cut -c1-110
done; done > dev/qablr.log 2>&1
echo DONE >> dev/qablr.log
