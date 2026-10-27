#!/bin/bash
# H200 probe: A = v184 (scored 2.0910), B = v192 = v184 + attention v215 (attn8q gatherer 64 regs / consumers 104 + lean
# gatherer loop; v213's lean L = 1 merge; page-bucket sort OFF; PQ + QRS as v193pq). Variant Bq112 = B with the old attn8q
# register split (_A_Q_CREG 112). usage: dev/make_ab40.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/make_ab_layer.py sub_v184.py sub_v192.py $OUT/sub_ab40.py $REPS --strip '[("Bq112", {"_A_Q_CREG": 112})]'
f=$OUT/sub_ab40.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
