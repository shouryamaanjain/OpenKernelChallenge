#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/qf6m_tests.log 2>/dev/null; do sleep 15; done
for f in sub_v353ko.py sub_v353k.py; do
  echo "=== $f"
  python3 dev/kprof.py $f 0,1,6,7 12 2>&1 | grep -E "^==|^ +[0-9]+ start|rror|Trace" | cut -c1-120
done > dev/q353o.log 2>&1
echo DONE >> dev/q353o.log
