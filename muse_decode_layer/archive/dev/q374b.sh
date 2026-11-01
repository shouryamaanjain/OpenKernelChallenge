#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v374h.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/q374b_tests.log
echo DONE >> dev/q374b_tests.log
S="2:full:1,4:full:1,8:full:1,12:full:1,15:full:1,16:full:1,17:full:1,24:full:1,31:full:1,32:full:1,33:full:1,48:full:1"
echo "=== sub_v374h.py" > dev/q374bn.log
MUSE_LT_SEARCH=0 REPS=20 timeout 1800 python3 dev/nearby.py sub_v374h.py "$S" 2>&1 | grep -E "^bs|fixed|Error|Trace" | cut -c1-150 >> dev/q374bn.log
echo DONE >> dev/q374bn.log
