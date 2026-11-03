#!/bin/bash
# ab230 (local first): sibling FULL builds at T = 32 in-layer vs XMOE (moe session plab2: apath0 = b0 build best at bs32
# locally, -2.7% vs W MAIN). Variants: A / A2 = XMOE (T >= 17); S32 = sibling b32 (WMAX_NV=32 + WCE); S0 = sibling b0
# (WCE, _MOEBK 0 -> every T on b0; only the T = 32 shapes are timed). All sibling builds compiled in prepare (xm False).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_ab230.py}
python3 dev/make_ab288.py ${BASE:-sub_v431nk.py} $OUT ${REPS:-150} 0 '{}' '[("S32", {"_XMOE_MINT": 33}), ("S0", {"_XMOE_MINT": 33, "_MOEBK": 0}), ("A2", {})]' '()'
python3 - "$OUT" <<'PY'
import sys
f = sys.argv[1]; s = open(f).read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1)]""")
old = "    xm = bool(_XMOE and _XMOE_MINT <= 17 and _MOEBK)\n"
assert s.count(old) == 1
s = s.replace(old, "    xm = False   # ab230: build the sibling b0 / b32 modules too\n")
open(f, "w").write(s)
compile(s, f, "exec")
print(f, len(s.encode()), "bytes")
PY
