#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab168.py --no-bench 2>&1 | grep -E "^AB|PASS 1|FAIL|Error|error:|prepare done|Trace" | cut -c1-220 > dev/q168.log
echo DONE >> dev/q168.log
