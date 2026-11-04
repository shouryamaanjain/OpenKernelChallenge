#!/bin/bash
cd /work/muse_decode_layer
MUSE_XUP16=1 MUSE_XUP=1 python3 dev/run_judge.py /work/muse_decode_layer sub_v483.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|Traceback|illegal" | cut -c1-140 > dev/kt_xup16.log
echo "DONE $(grep -c 'test PASS' dev/kt_xup16.log) PASS $(grep -cE 'FAIL|Error|Traceback|illegal' dev/kt_xup16.log) bad" >> dev/kt_xup16.log
python3 dev/xup16_equal.py sub_v483.py 40 > dev/xup16_equal.log 2>&1; echo EXIT $? >> dev/xup16_equal.log
