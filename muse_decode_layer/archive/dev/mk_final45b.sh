#!/bin/bash
# final45 from sub_v476.py (= final44n + PER + v475/v476 ring instances; qfx v476) with knob defaults set:
# usage: OUT=sub_final45.py PSS=1 PSS16=2 PDEEP8=0 PDEEP16=0 PREWE=8 bash dev/mk_final45b.sh
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_final45.py}
python3 - sub_v476.py "$OUT" <<PY
import sys, re
src, out = sys.argv[1:3]
s = open(src).read()
def knob(name, val):
    global s
    pat = re.compile(r'^(' + re.escape(name) + r' = int\(os\.environ\.get\("MUSE_[A-Z0-9_]+", ")([^"]*)("\)\))', re.M)
    assert len(pat.findall(s)) == 1, name
    s = pat.sub(lambda m: m.group(1) + str(val) + m.group(3), s)
knob("_PSS", ${PSS:-1}); knob("_PSS16", ${PSS16:-2}); knob("_PDEEP8", ${PDEEP8:-0}); knob("_PDEEP16", ${PDEEP16:-0})
knob("_PREW_E", ${PREWE:-8}); knob("_PER", 1)
compile(s, out, "exec")
n = len(s.encode()); assert n < 1_000_000, n
open(out, "w").write(s)
print(out, n, "bytes")
PY
