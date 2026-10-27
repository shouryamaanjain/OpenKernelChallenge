#!/bin/bash
# H200 probe: the layer's T >= 16 MoE rebased onto muse_moe_w4a16 v118 (their final flags, no PIPECLAIM).
# A = v174 (v170b, moe8 16 warps for T <= 8, sibling v107-era MoE above), B = v176 (same knobs, v118 MoE).
# variant: Bd25 = B with the moe8 dynamic tail (T <= 8). usage: dev/make_ab32.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v174.py sub_v176.py $OUT/sub_ab32.py $REPS --own-moe '[("Bd25", {"_M8DYN": 25})]'
f=$OUT/sub_ab32.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
