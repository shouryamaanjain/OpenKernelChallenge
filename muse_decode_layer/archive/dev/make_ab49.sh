#!/bin/bash
# H200 self probe on v209: A = moe8 W2 warming off (_M8WARM 0), B = v209 (warming on); variants Bog = B + o-proj on 116
# CTAs x 10 stages at T <= 8 sliding (_OGRID 116: every unit prefetched before the wait), Bdy = B + moe8 dynamic tail 25.
# usage: dev/make_ab49.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v209.py sub_v209.py $OUT/sub_ab49.py $REPS --strip --self '{"_M8WARM": 0}' '[("Bog", {"_OGRID": 116}), ("Bdy", {"_M8DYN": 25})]'
f=$OUT/sub_ab49.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__\|__SHARE_ATTN__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
