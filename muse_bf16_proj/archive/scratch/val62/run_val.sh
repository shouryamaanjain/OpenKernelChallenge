#!/bin/bash
cd /work/muse_decode_layer
S=$(cat /work/muse_bf16_proj/scratch/val62/shapes.txt)
V=/work/muse_bf16_proj/scratch/val62
REPS=10 MUSE_LT_SEARCH=0 timeout 3600 python3 dev/nearby.py $V/v62a.py "$S" > $V/near_v62a.log 2>&1
MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 3600 python3 dev/seed_robust.py $V/v62a.py 121,122,123,124,125,126,127,128,129,130,131,132 > $V/seeds_v62a.log 2>&1
echo ALLDONE > $V/val_done.flag
