#!/bin/bash
# H200 probe: A = v184 (scored 2.0910), B = v190 = v184 + attention v213 (+ PQ / QRS as v193pq): bucketed (page-sorted)
# gathers for q_len-1 full attention (flag bit 23, _A_SORT_L1) and the lean L = 1 merge. Variant Bns = B with the sort
# off (H100 in-layer: sort +11 us at d32 full, d16 full -1; lean merge +1 us at d1 sliding). usage: dev/make_ab39.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v184.py sub_v190.py $OUT/sub_ab39.py $REPS --strip '[("Bns", {"_A_SORT_L1": False})]'
f=$OUT/sub_ab39.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
