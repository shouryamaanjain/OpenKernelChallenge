#!/bin/bash
# H200 probe: A = v192, B = v197 = v192 + moe8 pmode at T <= 8 (pooler + router GEMV, routing and the experts in one
# persistent kernel: no wgemmc pooler / moeprep kernels; the MoE weights stream right after the pooler tiles; one grid
# barrier; per-token RMS factors summed after it without another barrier).
# Variants: Bt1 = pmode only at T = 1 (_M8P_MAXT 1), Bn1 / Bn3 = 1 / 3 MoE stages issued before the consumers' token-row
# loads (_M8P_NEARLY, default 2). usage: dev/make_ab42.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v192.py sub_v197.py $OUT/sub_ab42.py $REPS --strip '[("Bt1", {"_M8P_MAXT": 1}), ("Bn1", {"_M8P_NEARLY": 1}), ("Bn3", {"_M8P_NEARLY": 3})]'
f=$OUT/sub_ab42.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
