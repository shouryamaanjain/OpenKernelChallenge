#!/bin/bash
# H200 probe: A = v200, B = v201 (GEMV producers issue x tiles before the post-wait weight tiles). usage: dev/make_ab43.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v200.py sub_v201.py $OUT/sub_ab43.py $REPS --strip --own-main '[]'
f=$OUT/sub_ab43.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
