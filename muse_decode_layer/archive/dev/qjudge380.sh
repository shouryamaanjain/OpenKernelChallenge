#!/bin/bash
cd /work/muse_decode_layer
for f in sub_v380h.py sub_v375h.py sub_v380h.py sub_v375h.py; do
  echo "=== $f"
  MUSE_LT_SEARCH=0 python3 dev/run_judge.py /work/muse_decode_layer $f 2>&1 | grep -E "speedup|score|load|decode|verify|Error|Trace" | grep -v "^test" | cut -c1-160
done > dev/qjudge380.log 2>&1
echo DONE >> dev/qjudge380.log
