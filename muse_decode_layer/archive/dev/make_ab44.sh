#!/bin/bash
# H200 probe: A = v200 (moe v118 cost model), B = v202 (moe v126 cost model WC 152/182/208/244). usage: dev/make_ab44.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v200.py sub_v202.py $OUT/sub_ab44.py $REPS --strip --own-moe '[]'
f=$OUT/sub_ab44.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
