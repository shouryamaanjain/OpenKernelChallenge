#!/bin/bash
cd /work/muse_decode_layer
python3 dev/run_judge.py /work/muse_decode_layer sub_final45f4.py --no-bench 2>&1 | grep -E "PASS|FAIL|Error|error:|Trace" | cut -c1-140 > dev/kt_f4.log
echo "DONE $(grep -c 'test PASS' dev/kt_f4.log) PASS $(grep -cE 'FAIL|Error|Trace' dev/kt_f4.log) bad" >> dev/kt_f4.log
