#!/bin/bash
cd /work/muse_decode_layer
for f in sub_v355p6.py sub_v355k.py sub_v355p10.py sub_v355p6.py sub_v355k.py sub_v355p10.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 2,3,4,5 12 2>&1 | grep -E "^==" | cut -c1-90
done > dev/qpool.log 2>&1
echo DONE >> dev/qpool.log
