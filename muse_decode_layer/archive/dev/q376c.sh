#!/bin/bash
cd /work/muse_decode_layer
MUSE_LT_SEARCH=0 timeout 3000 python3 dev/robust_sweep.py sub_v376h.py 2>&1 | grep -vE "^\s*$" | cut -c1-200 > dev/q376c_sweep.log
echo DONE >> dev/q376c_sweep.log
MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 2400 python3 dev/seed_robust.py sub_v376h.py 51,52,53,54 2>&1 | grep -E "PASS|FAIL|rror|Trace" | cut -c1-200 > dev/q376c_seeds.log
echo DONE >> dev/q376c_seeds.log
