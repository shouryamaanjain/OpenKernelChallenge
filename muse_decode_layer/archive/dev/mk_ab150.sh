#!/bin/bash
# ab150: YTOK (token-major ybuf from XMOE's WGS epilogue + lfin rows from topk_ids: one L2 round trip less per token)
# off (A, A2) vs on (B, B2). Base v363 = v362 + YTOK. Loads with XMOE: verify 32 / verify 16 / decode 32.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v363r.py sub_v363p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17' > /dev/null
python3 dev/make_ab288.py sub_v363p.py sub_ab150.py ${REPS:-60} 0 '{"_YTOK": 0}' '[("B2", {}), ("A2", {"_YTOK": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab150.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1)]""")
open("sub_ab150.py", "w").write(s)
compile(s, "sub_ab150.py", "exec")
n = len(s.encode())
print("sub_ab150.py", n, "bytes; Apache", s.count("Apache"), "keell", s.count("keell0renz"))
assert n < 1_000_000
PY
