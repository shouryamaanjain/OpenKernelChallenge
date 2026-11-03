#!/bin/bash
# ab215 (H200): RTC (v424) per-bucket XMOE cost tables in-layer. Each variant sets bucket 0 (d32) / 2 (v16) / 3 (v32):
#   A, B, A2 = compiled tables (D / D / D)
#   V1, V1b  = T88 / M15 / M15   (T88 = the moe session's H200 bucket-0 table: phase-A N8 88, phase-B N8 92)
#   V2, V2b  = M30 / M30 / M30   (every entry -30; local H100 d32 s -1.0%)
#   V3       = T80 / N96 / N96   (T80: N8 80 / 84; N96: N8 96 / 96)
#   V4       = T88 / S / S       (S: the moe session's H200 per-stage times by N, xlab useg: 1 .. 1.62 x N8)
# Base sub_v424nk.py (final28 knobs + RTC). Loads: decode 32, verify 16, verify 32.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_ab215.py}
EXTRA=$(python3 - <<'PY'
A = (112, 135, 140, 158, 173, 185, 200, 207); B = (100, 104, 115, 123, 132, 144, 156, 174)
sh = lambda t, d: tuple(max(1, min(255, c + d)) for c in t)
D = (A, B); M15 = (sh(A, -15), sh(B, -15)); M30 = (sh(A, -30), sh(B, -30))
T88 = ((88,) + A[1:], (92,) + B[1:]); T80 = ((80,) + A[1:], (84,) + B[1:]); N96 = ((96,) + A[1:], (96,) + B[1:])
tab = lambda b0, b2, b3: {0: b0, 2: b2, 3: b3}
SA = (112, 126, 132, 142, 150, 160, 170, 182); SB = tuple(round(100 * c / 112) for c in SA)   # H200 stage-time ratios
S_ = (SA, SB)
V = [("V1", tab(T88, M15, M15)), ("V2", tab(M30, M30, M30)), ("V3", tab(T80, N96, N96)), ("V4", tab(T88, S_, S_)),
     ("V1b", tab(T88, M15, M15)), ("V2b", tab(M30, M30, M30)), ("A2", {})]
print(repr([(n, {"_XRTC": t}) for n, t in V]))
PY
)
python3 dev/make_ab288.py sub_v424nk.py $OUT ${REPS:-200} 0 '{"_XRTC": {}}' "$EXTRA" '()'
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
