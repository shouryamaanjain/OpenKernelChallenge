#!/bin/bash
cd /work/muse_decode_layer
for f in sub_final12.py sub_final16.py sub_final17.py; do
  MUSE_LT_SEARCH=0 python3 dev/run_judge.py /work/muse_decode_layer $f 2>&1 | grep -E "^ +(decode|verify)|^load|GEOMEAN|FAIL|Traceback" > dev/judge_${f%.py}.log
done
echo DONE > dev/judge3.done
