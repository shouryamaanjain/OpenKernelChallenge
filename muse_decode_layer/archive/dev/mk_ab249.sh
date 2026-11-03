#!/bin/bash
# ab249: v447 OGX on the H200 (real o-proj grid / 10 stages at T 9..32; base sub_v447.py = final38c + OGX code, defaults off).
# env VARS = python list of (name, dict) variants; default = the local ab248 set.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_ab249.py}
VARS=${VARS:-'[("G116", {"_OGT": 32, "_OGRID16": 116}), ("G116S10", {"_OGT": 32, "_OGRID16": 116, "_OGS": 10}), ("G132S10", {"_OGT": 32, "_OGRID16": 132, "_OGS": 10}), ("A2", {})]'}
python3 dev/make_ab288.py ${BASE:-sub_v447.py} $OUT.tmp ${REPS:-150} 0 '{}' "$VARS" '()' > /dev/null
python3 - "$OUT.tmp" <<'PY'
import sys
f = sys.argv[1]; s = open(f).read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("decode 16", 16, 1)]""")
open(f, "w").write(s)
PY
python3 dev/pystrip.py $OUT.tmp $OUT > /dev/null
rm -f $OUT.tmp
python3 -c "import sys; s=open('$OUT').read(); compile(s, '$OUT', 'exec'); n=len(s.encode()); assert n < 1000000, n; print('$OUT', n, 'bytes')"
