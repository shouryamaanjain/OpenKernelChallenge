#!/bin/bash
# H200 probe: attention session build in the layer. A = v170 (their v178pq), B = v171 (their vSIB, PQ) on the same MoE
# config. usage: dev/make_ab30.sh SIBVER [smoke]   (SIBVER e.g. 181 or 184)
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
V=$1; MODE=${2:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
python3 dev/build_v167.py sub_v170.py sub_v171a$V.py v171a$V /home/ubuntu/okc-work/muse_attention_decode/sub_v$V.py | tail -1
for f in sub_v170.py sub_v171a$V.py; do
  sed -e 's/os.environ.get("MUSE_MOEH", "8")/os.environ.get("MUSE_MOEH", "0")/' $f > dev/ab30_$(basename $f)
  grep -q 'os.environ.get("MUSE_MOEH", "0")' dev/ab30_$(basename $f)
done
python3 dev/make_ab_layer.py dev/ab30_sub_v170.py dev/ab30_sub_v171a$V.py $OUT/sub_ab30.py $REPS '[]'
f=$OUT/sub_ab30.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
