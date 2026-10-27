#!/bin/bash
# H200 probe: A = v184 (scored 2.0910), B = v189 = v184 + the fork's final moe8 (M8_TAIL: relaxed exit barrier + half-stage
# arrival; PFIRST off). Only the moe8 source differs. Variant: Bd25 = B with the dynamic tail (25%) re-tested on the new
# tail. usage: dev/make_ab38.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v184.py sub_v189.py $OUT/sub_ab38.py $REPS --strip '[("Bd25", {"_M8DYN": 25})]'
f=$OUT/sub_ab38.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
