#!/bin/bash
# H200 self probe on v250 (fork B): A = early first stages off (_M8ETMA 0 = v209 behaviour), B = v250 (early token rows
# + first stages from the table warp, W2 warming on); variants Bw0 = B without the dry W2 pass, Bx = both off.
# usage: dev/make_ab60.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v250.py sub_v250.py $OUT/sub_ab60.py $REPS --strip --self '{"_M8ETMA": 0}' '[("Bw0", {"_M8WARM": 0}), ("Bx", {"_M8ETMA": 0, "_M8WARM": 0})]'
f=$OUT/sub_ab60.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__\|__SHARE_ATTN__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
