#!/bin/bash
# H200 probe: v172 (attention v181 + attn8g3 LAYER_PDL) vs v170 (attention v178pq), same MoE knobs (hybrid off).
# usage: dev/make_ab31.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
for f in sub_v170.py sub_v172.py; do
  sed -e 's/os.environ.get("MUSE_MOEH", "8")/os.environ.get("MUSE_MOEH", "0")/' $f > dev/ab31_$(basename $f)
  grep -q 'os.environ.get("MUSE_MOEH", "0")' dev/ab31_$(basename $f)
done
python3 dev/make_ab_layer.py dev/ab31_sub_v170.py dev/ab31_sub_v172.py $OUT/sub_ab31.py $REPS '[("Bng3", {"G3": False})]'
f=$OUT/sub_ab31.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
