#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_v380h.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|prepare|Trace" | cut -c1-160 > dev/q380_tests.log
echo DONE >> dev/q380_tests.log
bash /work/muse_decode_layer/dev/qjudge380.sh
