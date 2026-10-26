#!/bin/bash
# H200 probe for the hybrid MoE (v169): A = v169 with _MOEH 0 (as v167), B = v169 (_MOEH 8 at T > 32) + variants.
# usage: dev/make_ab27.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
sed 's/os.environ.get("MUSE_MOEH", "8")/os.environ.get("MUSE_MOEH", "0")/' sub_v169.py > dev/sub_v169h0.py
grep -q 'os.environ.get("MUSE_MOEH", "0")' dev/sub_v169h0.py
python3 dev/make_ab_layer.py dev/sub_v169h0.py sub_v169.py $OUT/sub_ab27.py $REPS \
  '[("Bh6", {"_MOEH": 6}), ("Bht9", {"_MOEH_T": 9}), ("Bm8h", {"_MOE8_MAXT": 8, "_MOEH_T": 9})]'
f=$OUT/sub_ab27.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
