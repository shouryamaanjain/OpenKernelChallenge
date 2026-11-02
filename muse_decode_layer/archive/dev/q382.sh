#!/bin/bash
cd /work/muse_decode_layer
timeout 1500 python3 dev/run_judge.py /work/muse_decode_layer sub_v393.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error|Trace|rel|passed" | cut -c1-240 > dev/q393_tests.log
echo DONE >> dev/q393_tests.log
