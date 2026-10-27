#!/bin/bash
# H200 probe: A = v177 (v170 base, moe v118, 16-warp moe8 for T <= 8), B = v180 (+ T = 1 combine in the unpooler / bnd4z,
# attention v190, attn8q consumers-only wait, launch-completion edges off); A's main extension compiled separately,
# MoE shared (same v118 source). Variants: Bu0 = B without the combine fold, Blce = B + launch-completion edges at
# T > 32, Bg30 = B without attn8g3. Full-line comments stripped (1 MB limit). usage: dev/make_ab33.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v177.py sub_v180.py $OUT/sub_ab33.py $REPS --own-main --strip \
  '[("Bu0", {"_UCZ": 0}), ("Blce", {"_LCE": 1}), ("Bg30", {"G3": False})]'
f=$OUT/sub_ab33.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
