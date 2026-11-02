#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_tl395r.py --no-bench 2>&1 | grep -E "^TL|PASS|FAIL|Error|error:|prepare done|Trace" | cut -c1-200 > dev/q395tl.log
echo DONE >> dev/q395tl.log
