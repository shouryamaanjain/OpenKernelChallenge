#!/bin/bash
# robustness of the v348 candidate: 81-shape nearby sweep + held-out weight seeds (both take the GPU lock internally)
cd /work/muse_decode_layer
until grep -q DONE dev/q348t.log 2>/dev/null; do sleep 10; done
python3 dev/robust_sweep.py sub_v348k.py > dev/q348_sweep.log 2>&1
echo DONE >> dev/q348_sweep.log
MUSE_LT_SEARCH=0 python3 dev/seed_robust.py sub_v348k.py 1,7,12345,99991,31337,2024 > dev/q348_seeds.log 2>&1
echo DONE >> dev/q348_seeds.log
