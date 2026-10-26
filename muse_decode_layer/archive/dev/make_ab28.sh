#!/bin/bash
# H200 probe: moe8 in-flight cap 1 (DRAM fairness between SMs). A = v169 with moe8 up to T = 32, cap 0, no hybrid;
# B = the same with cap 1; variants: moe8 to T = 8 / 16 (cap 1), hybrid at T > 32 (cap 1). usage: dev/make_ab28.sh [smoke]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
MODE=${1:-}
REPS=30
OUT=.
if [ "$MODE" = smoke ]; then REPS=2; OUT=dev/smoke; fi
sed -e 's/os.environ.get("MUSE_MOEH", "8")/os.environ.get("MUSE_MOEH", "0")/' \
    -e 's/os.environ.get("MUSE_MOE8_MAXT", "1")/os.environ.get("MUSE_MOE8_MAXT", "32")/' sub_v169.py > dev/sub_v169a.py
sed -e 's/os.environ.get("MUSE_M8CAP", "0")/os.environ.get("MUSE_M8CAP", "1")/' dev/sub_v169a.py > dev/sub_v169c1.py
for f in dev/sub_v169a.py dev/sub_v169c1.py; do grep -q 'os.environ.get("MUSE_MOE8_MAXT", "32")' $f; grep -q 'os.environ.get("MUSE_MOEH", "0")' $f; done
grep -q 'os.environ.get("MUSE_M8CAP", "1")' dev/sub_v169c1.py
python3 dev/make_ab_layer.py dev/sub_v169a.py dev/sub_v169c1.py $OUT/sub_ab28.py $REPS \
  '[("Bm8", {"_MOE8_MAXT": 8}), ("Bm16", {"_MOE8_MAXT": 16}), ("Bh8", {"_MOEH": 8})]'
f=$OUT/sub_ab28.py
n=$(grep -c "__OWN_MOE__\|__OWN_LT__\|__OWN_MAIN__\|__REPS__\|__AB_SRC__" $f || true)
echo "$f $(stat -c %s $f) bytes, placeholders $n"
