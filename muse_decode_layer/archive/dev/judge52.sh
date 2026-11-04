#!/bin/bash
cd /work/muse_decode_layer
MUSE_LT_SEARCH=0 python3 dev/run_judge.py /work/muse_decode_layer sub_final52.py 2>&1 | grep -E "^ +(decode|verify)|^load|GEOMEAN|FAIL|Traceback" > dev/judge_sub_final52_nov4.log
echo DONE > dev/judge52.done
