#!/bin/bash
# H200 probe: moe8 dynamic tail. A = v170 with _M8DYN 0, moe8 up to T = 32, no hybrid; B = the same with _M8DYN 25;
# variants: dyn 50, moe8 to T = 8 (dyn 25), hybrid at T > 32 (dyn 25). usage: dev/make_ab29.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
sed -e 's/os.environ.get("MUSE_MOEH", "8")/os.environ.get("MUSE_MOEH", "0")/' \
    -e 's/os.environ.get("MUSE_MOE8_MAXT", "1")/os.environ.get("MUSE_MOE8_MAXT", "32")/' sub_v170.py > dev/sub_v170b.py
sed -e 's/os.environ.get("MUSE_M8DYN", "25")/os.environ.get("MUSE_M8DYN", "0")/' dev/sub_v170b.py > dev/sub_v170a.py
for f in dev/sub_v170a.py dev/sub_v170b.py; do grep -q 'os.environ.get("MUSE_MOE8_MAXT", "32")' $f; grep -q 'os.environ.get("MUSE_MOEH", "0")' $f; done
grep -q 'os.environ.get("MUSE_M8DYN", "0")' dev/sub_v170a.py
python3 dev/make_ab_layer.py dev/sub_v170a.py dev/sub_v170b.py $OUT/sub_ab29.py $REPS \
  '[("Bd50", {"_M8DYN": 50}), ("Bm8", {"_MOE8_MAXT": 8}), ("Bh8", {"_MOEH": 8})]'
f=$OUT/sub_ab29.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
