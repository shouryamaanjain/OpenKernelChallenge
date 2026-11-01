#!/bin/bash
cd /work/muse_decode_layer
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab155.py --no-bench 2>&1 | grep -E "^AB|FAIL|Error|error:|prepare done|Trace" | cut -c1-220 > dev/q155.log
echo DONE >> dev/q155.log
MUSE_LT_SEARCH=0 timeout 3000 python3 dev/robust_sweep.py sub_v375h.py 2>&1 | grep -vE "^\s*$" | cut -c1-200 > dev/q375c_sweep.log
echo DONE >> dev/q375c_sweep.log
MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 2400 python3 dev/seed_robust.py sub_v375h.py 41,42,43,44 2>&1 | grep -E "PASS|FAIL|rror|Trace" | cut -c1-200 > dev/q375c_seeds.log
echo DONE >> dev/q375c_seeds.log
