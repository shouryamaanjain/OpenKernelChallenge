#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/qxk3.log 2>/dev/null; do sleep 15; done
python3 dev/robust_sweep.py sub_v350k.py > dev/q350_sweep.log 2>&1
echo DONE >> dev/q350_sweep.log
MUSE_LT_SEARCH=0 python3 dev/seed_robust.py sub_v350k.py 1,7,12345,99991,31337,2024 > dev/q350_seeds.log 2>&1
echo DONE >> dev/q350_seeds.log
