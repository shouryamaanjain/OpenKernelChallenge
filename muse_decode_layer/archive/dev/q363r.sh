#!/bin/bash
cd /work/muse_decode_layer
MUSE_LT_SEARCH=0 timeout 3000 python3 dev/robust_sweep.py sub_v363k.py 2>&1 | grep -vE "^\s*$" | cut -c1-200 > dev/q363_sweep.log
echo DONE >> dev/q363_sweep.log
MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 2400 python3 dev/seed_robust.py sub_v363k.py 11,12,13,14 2>&1 | grep -E "PASS|FAIL|rror|Trace" | cut -c1-200 > dev/q363_seeds.log
echo DONE >> dev/q363_seeds.log
