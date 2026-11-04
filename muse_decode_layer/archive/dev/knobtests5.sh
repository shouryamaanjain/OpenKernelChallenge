#!/bin/bash
cd /work/muse_decode_layer
MUSE_WXUP=1 MUSE_XUP=1 python3 dev/run_judge.py /work/muse_decode_layer sub_v484.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|Traceback|illegal" | cut -c1-140 > dev/kt_wxup.log
echo "DONE $(grep -c 'test PASS' dev/kt_wxup.log) PASS $(grep -cE 'FAIL|Error|Traceback|illegal' dev/kt_wxup.log) bad" >> dev/kt_wxup.log
python3 dev/wxup_equal.py sub_v484.py 40 > dev/wxup_equal.log 2>&1; echo EXIT $? >> dev/wxup_equal.log
