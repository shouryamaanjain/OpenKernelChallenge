#!/bin/bash
cd /work/muse_decode_layer
for f in sub_final49.py sub_final46c.py; do
  MUSE_LT_SEARCH=0 python3 dev/run_judge.py /work/muse_decode_layer $f 2>&1 | grep -E "^ +(decode|verify)|^load|GEOMEAN|speedup|FAIL|Traceback" > dev/judge_${f%.py}_nov4.log
done
echo DONE > dev/judge49.done
