#!/bin/bash
# H200 self probe on v206 (= v204b + unpooler on proj's wq NT128 for 32 < T <= 128): A = ONEH off, attn8g3<FULL> off,
# phase-1 pool v118 (_MOEDQ1 0), cuBLAS unpooler at T > 32 (_UKUNP 3); B = defaults. Variants: Bo0 / Bg0 / Bq0 / Bu3 = B
# with one of them off, Bq1 = DQ1 in every phase 1. usage: dev/make_ab47.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v206.py sub_v206.py $OUT/sub_ab47.py $REPS --strip --self '{"ONEH_B1": 0, "_A_G3F": 0, "_MOEDQ1": 0, "_UKUNP": 3}' \
  '[("Bo0", {"ONEH_B1": 0}), ("Bg0", {"_A_G3F": 0}), ("Bq0", {"_MOEDQ1": 0}), ("Bq1", {"_MOEDQ1": 1}), ("Bu3", {"_UKUNP": 3})]'
f=$OUT/sub_ab47.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
