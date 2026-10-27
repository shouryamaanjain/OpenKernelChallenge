#!/bin/bash
# H200 self probe on v194 (= v192 + early-pooler knobs (v193) + the proj session's rd (VE) qkv at T <= 16 (v191)):
# B = defaults (_QRD 1, _BND4_ET 1, _PSS 1 (pooler 8 stages at T <= 8, launched at boundary #1's entry), _OPC 0);
# A = all off (= v192). Variants: Bq0 = early pooler only (_QRD 0), Be0 = rd qkv only (_BND4_ET 0, _PSS 0),
# Bopc = B + 12-bit o-proj with 6 stages (_OPC 1). usage: dev/make_ab41.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v194.py sub_v194.py $OUT/sub_ab41.py $REPS --strip --self '{"_QRD": 0, "_BND4_ET": 0, "_PSS": 0}' \
  '[("Bq0", {"_QRD": 0}), ("Be0", {"_BND4_ET": 0, "_PSS": 0}), ("Bopc", {"_OPC": 1})]'
f=$OUT/sub_ab41.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
