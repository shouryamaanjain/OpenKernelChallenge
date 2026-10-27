#!/bin/bash
# H200 self probe on v187p (= v184 + pooler ring knob, default deep): A = _PSTG 0 (= v184), B = _PSTG 1 (wgemmc 14 / 12 / 12
# stages), Bpw8 / Bpw2 = B with 8 / 2 pre-wait pooler stages (default 4). usage: dev/make_ab37.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v187p.py sub_v187p.py $OUT/sub_ab37.py $REPS --strip --self '{"_PSTG": 0}' \
  '[("Bpw8", {"_PREW": 8}), ("Bpw2", {"_PREW": 2})]'
f=$OUT/sub_ab37.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
