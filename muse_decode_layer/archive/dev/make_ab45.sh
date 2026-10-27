#!/bin/bash
# H200 probe: A = v200, B = v203b (attention v235 = v226f11 + attn8q one-row swizzled ring: ONEH for q_len 1 sliding at batch 1, attn8g3<FULL> for q_len 8
# full at batch 1). Variants: Bo0 = B without ONEH, Bg0 = B without attn8g3<FULL> (v1 full back on the head kernel).
# usage: dev/make_ab45.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v200.py sub_v203b.py $OUT/sub_ab45.py $REPS --strip '[("Bo0", {"ONEH_B1": 0}), ("Bg0", {"_A_G3F": 0})]'
f=$OUT/sub_ab45.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
