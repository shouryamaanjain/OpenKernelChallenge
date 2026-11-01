#!/bin/bash
# final13 = finalize(sub_v375r.py) with the Nov 2 H200 probe verdicts:
#   HS=1|0 (ab152: decode-full hidden sort), MERGEF=1|0 (ab154), G3=1|0 (ab155: attn8g3 for verify 32 sliding)
# usage: HS=1 MERGEF=0 G3=0 bash dev/mk_final13.sh [out=sub_final13.py]
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${1:-sub_final13.py}
K="_XMOE_MINT=17,_BND6=0,_WCMS=0,_LT_SEARCH=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=${MERGEF:-0},_A_HSORT=${HS:-1}"
python3 dev/finalize.py sub_v375r.py $OUT "$K" | tail -1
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
