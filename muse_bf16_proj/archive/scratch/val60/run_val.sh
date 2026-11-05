#!/bin/bash
cd /work/muse_decode_layer
S=$(cat /work/muse_bf16_proj/scratch/val60/shapes.txt)
V=/work/muse_bf16_proj/scratch/val60
REPS=10 MUSE_LT_SEARCH=0 timeout 3600 python3 dev/nearby.py $V/v60g.py "$S" > $V/near_v60g.log 2>&1
MUSE_A_HSDT=1 REPS=10 MUSE_LT_SEARCH=0 timeout 3600 python3 dev/nearby.py $V/v60h.py "$S" > $V/near_v60h.log 2>&1
MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 3600 python3 dev/seed_robust.py $V/v60g.py 101,102,103,104,105,106,107,108,109,110,111,112 > $V/seeds_v60g.log 2>&1
MUSE_A_HSDT=1 MUSE_LT_SEARCH=0 flock /work/.gpu.lock timeout 3600 python3 dev/seed_robust.py $V/v60h.py 113,114,115,116,117,118,119,120 > $V/seeds_v60h.log 2>&1
echo ALLDONE > $V/val_done.flag
