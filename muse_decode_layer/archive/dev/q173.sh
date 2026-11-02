#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab173.py --no-bench 2>&1 | grep -E "^AB|PASS 1|FAIL|Error|error:|prepare done|Trace" | cut -c1-220 > dev/q173.log
echo DONE >> dev/q173.log
