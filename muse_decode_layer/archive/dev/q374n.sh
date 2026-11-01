#!/bin/bash
cd /work/muse_decode_layer
S="2:full:1,4:full:1,8:full:1,12:full:1,15:full:1,17:full:1,24:full:1,31:full:1,33:full:1,48:full:1,64:full:1"
for f in sub_v374k.py sub_v369k.py; do
  echo "=== $f"
  MUSE_LT_SEARCH=0 REPS=20 timeout 1800 python3 dev/nearby.py $f "$S" 2>&1 | grep -E "^bs|fixed|Error|Trace" | cut -c1-150
done > dev/q374n.log 2>&1
echo DONE >> dev/q374n.log
