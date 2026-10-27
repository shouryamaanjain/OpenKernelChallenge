#!/bin/bash
# H200 probe: A = v184 (in scoring), B = v185 = v184 + moe8 producer-first start (the producer warp builds the tables and
# issues the first W13 stages right after the PDL wait). Only the moe8 source differs (A compiles its own moe8 module).
# Variant: Bm16 = B with moe8 also at T = 16 (it lost 2.4% there before the fork's speedups). usage: dev/make_ab36.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v184.py sub_v185.py $OUT/sub_ab36.py $REPS --strip '[("Bm16", {"_MOE8_MAXT": 16})]'
f=$OUT/sub_ab36.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
