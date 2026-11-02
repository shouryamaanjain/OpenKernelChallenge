#!/bin/bash
# final17 = finalize(v397 = v391 + PSS16) with v375h's knobs + _PSS16 2 (16 < T <= 32 pooler ring S 6), if ab172's F wins.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${1:-sub_final17.py}
python3 dev/build_v383.py sub_v375r.py sub_v383.py > /dev/null
python3 dev/build_v384.py sub_v383.py sub_v384.py > /dev/null
python3 dev/build_v388.py sub_v384.py sub_v388.py > /dev/null
python3 dev/build_v391.py sub_v388.py sub_v391.py > /dev/null
python3 dev/build_v397.py sub_v391.py sub_v397.py > /dev/null
K="_XMOE_MINT=17,_BND6=0,_WCMS=0,_LT_SEARCH=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=0,_A_HSORT=${HS:-1},_PSS16=${PSS16:-2},_OGRID_FULL=${OGF:-0}"
python3 dev/finalize.py sub_v397.py $OUT "$K" | tail -1
sed -i "s/^_M8XB = int(os.environ.get(\"MUSE_M8XB\", \"1\"))/_M8XB = int(os.environ.get(\"MUSE_M8XB\", \"${XB:-1}\"))/; s/^_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))/_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"${FR:-1}\"))/" $OUT
grep -q "MUSE_M8XB\", \"${XB:-1}\"" $OUT && grep -q "MUSE_M8FR\", \"${FR:-1}\"" $OUT
if [ "${G3:-0}" = "1" ]; then
  sed -i 's/^G3_BATCHES = (1, 16)$/G3_BATCHES = (1, 16, 32)/' $OUT
  grep -q "^G3_BATCHES = (1, 16, 32)$" $OUT
fi
python3 - "$OUT" <<'PY'
import sys
f = sys.argv[1]; s = open(f).read(); n = len(s.encode())
compile(s, f, "exec"); assert n < 1_000_000 and "keell0renz" not in s
print(f, n, "bytes")
PY
