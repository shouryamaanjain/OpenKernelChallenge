#!/bin/bash
# ab214: RTC (v424) in-job A/B of XMOE stream-K cost tables at T = 32 / 128 / 256 (buckets 0 / 2 / 3; each variant sets
# all three, each load only reads its own bucket). A / B / A2 = compiled tables; N100 = phase-A N8 cost 100 (moe session's
# xlab79 bs32 winner); M15 / M30 = every entry -15 / -30 (smaller fixed per-stage part = the H200's faster DRAM);
# P20 = +20 (the other direction). Base sub_v424nk.py (final28 knobs + RTC).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_ab214.py}
EXTRA=$(python3 - <<'PY'
A = (112, 135, 140, 158, 173, 185, 200, 207); B = (100, 104, 115, 123, 132, 144, 156, 174)
def tab(ta, tb): return {0: (ta, tb), 2: (ta, tb), 3: (ta, tb)}
sh = lambda t, d: tuple(max(1, min(255, c + d)) for c in t)
V = [("N100", tab((100,) + A[1:], B)), ("M15", tab(sh(A, -15), sh(B, -15))), ("M30", tab(sh(A, -30), sh(B, -30))),
     ("P20", tab(sh(A, 20), sh(B, 20))), ("A2", {})]
print(repr([(n, {"_XRTC": t}) for n, t in V]))
PY
)
python3 dev/make_ab288.py sub_v424nk.py $OUT ${REPS:-150} 0 '{"_XRTC": {}}' "$EXTRA" '()'
python3 - "$OUT" <<'PY'
import sys
f = sys.argv[1]; s = open(f).read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("verify 16", 16, 8), ("verify 32", 32, 8)]""")
open(f, "w").write(s)
compile(s, f, "exec")
n = len(s.encode()); print(f, n, "bytes; keell", s.count("keell0renz")); assert n < 1000000
PY
