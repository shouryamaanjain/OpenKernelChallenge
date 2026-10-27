#!/bin/bash
# H200 probe: A = v180 (scored 2.0575), B = v182 = v180 + the fork's moe8 (reducer warp, slot-reuse fix, faster combine
# loads) + attention v193 (v192 consumer trims; QRS is off under PQ) with attn8g3 off. Main / MoE sources identical
# (shared); A compiles its own attention and moe8 modules. Variants: Bd25 = B + moe8 dynamic tail 25, Bg3 = B with
# attn8g3 on. usage: dev/make_ab34.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v180.py sub_v182.py $OUT/sub_ab34.py $REPS --strip \
  '[("Bd25", {"_M8DYN": 25}), ("Bg3", {"G3": True})]'
f=$OUT/sub_ab34.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
