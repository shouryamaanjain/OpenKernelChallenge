#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/qtl349.log 2>/dev/null; do sleep 15; done
for f in xk_layer.py sub_v348k.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 0,1,3,7 12 2>&1 | grep -E "^==|^ +[0-9]+ start" | cut -c1-130
done > dev/qxk3.log 2>&1
echo DONE >> dev/qxk3.log
