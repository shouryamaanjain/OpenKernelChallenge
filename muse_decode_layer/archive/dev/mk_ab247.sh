#!/bin/bash
# ab247: v445 CDR (cooperative drain of the last split-K segment in wgemm / wgemmc) on the H200.
# Variants: A / A2 = CDR off; C / C2 = CDR on at every T (local ab246: d32 +0.22, d16 +0.65, v1 +0.70, d1 -0.15%).
# Shapes: the loads whose o-proj / unpooler run on wgemm / wgemmc (T <= 32).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_ab247.py}
python3 dev/make_ab288.py ${BASE:-sub_v446nk.py} $OUT.tmp ${REPS:-150} 0 '{}' '[("C", {"_CDR": 1}), ("A2", {}), ("C2", {"_CDR": 1})]' '()'
python3 - "$OUT.tmp" <<'PY'
import sys
f = sys.argv[1]; s = open(f).read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]""")
open(f, "w").write(s)
PY
python3 dev/pystrip.py $OUT.tmp $OUT > /dev/null
rm -f $OUT.tmp
python3 -c "import sys; s=open('$OUT').read(); compile(s, '$OUT', 'exec'); print('$OUT', len(s.encode()), 'bytes')"
