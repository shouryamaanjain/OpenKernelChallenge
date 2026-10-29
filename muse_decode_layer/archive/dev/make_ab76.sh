#!/bin/bash
# H200 self probe on v261 (absorbed o-proj): A = _ABS 0 (= v241 path), B = _ABS 1 at T <= 8 (v260 default);
# variants B32 = absorbed up to T 32, Bt0 = + attention trigger at entry (opk launches earlier), B32t0 = both,
# Bg132 = opk on 132 CTAs on sliding layers too.
# usage: dev/make_ab76.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v261.py sub_v261.py $OUT/sub_ab76.py $REPS --strip --self '{"_ABS": 0}' '[("B32", {"_ABSMAXT": 32}), ("Bt0", {"_A_LTRIG": 0}), ("B32t0", {"_ABSMAXT": 32, "_A_LTRIG": 0}), ("Bg132", {"_ABSG": 132})]'
f=$OUT/sub_ab76.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__\|__SHARE_ATTN__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
