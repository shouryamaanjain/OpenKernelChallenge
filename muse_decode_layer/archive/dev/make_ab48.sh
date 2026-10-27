#!/bin/bash
# H200 probe: A = v203b (moe v118 kernel), B = v204b (moe v128 rebase, v118 W costs, DQ1A); variant Bq0 = B with the phase-1
# pool off (= v118 behaviour on v128 code). Validates the rebase end to end. --share-attn: identical attention sources.
# usage: dev/make_ab48.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v203b.py sub_v204b.py $OUT/sub_ab48.py $REPS --strip --own-moe --share-attn '[("Bq0", {"_MOEDQ1": 0})]'
f=$OUT/sub_ab48.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__\|__SHARE_ATTN__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
