#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/qtl355.log 2>/dev/null; do sleep 15; done
for f in sub_v355bp.py sub_v355k.py sub_v355bp.py sub_v355k.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 8,10 12 2>&1 | grep -E "^==|bnd7" | cut -c1-110
done > dev/qbp.log 2>&1
echo DONE >> dev/qbp.log
