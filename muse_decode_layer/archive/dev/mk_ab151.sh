#!/bin/bash
# ab151: U8C (T <= 8 non-z unpooler on our 12-bit tiles, wgemmc) off (A, A2) vs on (B, B2). Base v365 = v363 + U8C.
# Loads: verify 1 (T = 8; decode 1 runs the z-mode path, unchanged).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v365r.py sub_v365p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17' > /dev/null
python3 dev/make_ab288.py sub_v365p.py sub_ab151.py ${REPS:-120} 0 '{"_U8C": 0}' '[("B2", {}), ("A2", {"_U8C": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab151.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 1", 1, 8)]""")
open("sub_ab151.py", "w").write(s)
compile(s, "sub_ab151.py", "exec")
n = len(s.encode())
print("sub_ab151.py", n, "bytes; Apache", s.count("Apache"), "keell", s.count("keell0renz"))
assert n < 1_000_000
PY
