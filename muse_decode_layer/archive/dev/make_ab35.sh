#!/bin/bash
# H200 probe: A = v180 (scored 2.0575), B = v184 = v180 + the fork's moe8 + attention v193pq (v192 trims + QRS with PQ:
# high Q plane from registers, low plane from smem) + attn8g3 off + z-mode as a compile-time template parameter (the
# runtime branch had inflated wgemm_kernel 48 -> 152 and bnd4_kernel 60 -> 148 registers in every instantiation).
# A compiles its own main, attention and moe8 modules (the main source differs now); MoE (v118) shared.
# Variants: Bu0 = B without the T = 1 combine fold, Bd25 = B + moe8 dyn 25, Bg3 = B with attn8g3 on, Bm0 = B with
# the moe session v118 kernel at T <= 8 (no moe8, no fold).
# usage: dev/make_ab35.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v180.py sub_v184.py $OUT/sub_ab35.py $REPS --own-main --strip \
  '[("Bu0", {"_UCZ": 0}), ("Bd25", {"_M8DYN": 25}), ("Bg3", {"G3": True}), ("Bm0", {"_MOE8_MAXT": 0})]'
f=$OUT/sub_ab35.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
