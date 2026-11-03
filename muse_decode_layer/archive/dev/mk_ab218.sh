#!/bin/bash
# ab218 (H200): RTC (v424) per-bucket XMOE cost tables in-layer, base sub_v429nk.py (final28 knobs + RTC + SW; no EP:
# EREL / PFL2 lost on the H200, moe session xlab81). Each variant sets bucket 0 (d32) / 2 (v16) / 3 (v32):
#   A, B, A2 = compiled tables          T1, T1b = T88 / M15 / M15        T2 = M30 x3
#   T4 = T88 / S / S (H200 stage-time ratios, compressed)                T5 = T80 / X / X (X: wide entries expanded, N64/N8 2.07)
#   T6 = T96 / N96 / N96 (N8 lowered, = relative expansion)
# T88 = the moe session's H200 bucket-0 table (A N8 88, B N8 92; tlab2 -2.09% at bs32/40; local d32 +1.2%).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_ab218.py}
EXTRA='(lambda A,B,sh,tb,X:[("T1",{"_XRTC":tb(((88,)+A[1:],(92,)+B[1:]),(sh(A,-15),sh(B,-15)))}),("T2",{"_XRTC":tb((sh(A,-30),sh(B,-30)),(sh(A,-30),sh(B,-30)))}),("T4",{"_XRTC":tb(((88,)+A[1:],(92,)+B[1:]),((112,126,132,142,150,160,170,182),(100,112,118,127,134,143,152,162)))}),("T5",{"_XRTC":tb(((80,)+A[1:],(84,)+B[1:]),X)}),("T6",{"_XRTC":tb(((96,)+A[1:],(96,)+B[1:]),((96,)+A[1:],(96,)+B[1:]))}),("T1b",{"_XRTC":tb(((88,)+A[1:],(92,)+B[1:]),(sh(A,-15),sh(B,-15)))}),("A2",{"_XRTC":{}})])((112,135,140,158,173,185,200,207),(100,104,115,123,132,144,156,174),lambda t,d:tuple(max(1,min(255,c+d)) for c in t),lambda b0,b23:{0:b0,2:b23,3:b23},((112,140,150,172,190,205,222,232),(100,108,122,133,145,160,174,195)))'
python3 dev/make_ab288.py sub_v429nk.py $OUT ${REPS:-200} 0 '{"_XRTC": {}}' "$EXTRA" '()'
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
