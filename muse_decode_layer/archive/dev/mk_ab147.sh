#!/bin/bash
# ab147: D1K (the moe session's bs-1 MoE kernel, our team's code) at T = 1 (B, B2) vs moe8 + z-mode tail (A, A2).
# Base v359 = v356 + D1K. Probe file only: XMOE stripped (its CUDA string emptied, _XMOE 0) to fit 1 MB -- T >= 17 run on
# the sibling, which the decode 1 loads never use. Loads: decode 1 only.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v359r.py sub_v359px.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XMOE=0'
python3 - <<'PY'
import re
s = open("sub_v359px.py").read()
m = re.search(r"^_X_CUDA_SRC = r'''", s, re.M)
j = s.index("'''", m.end())
s = s[:m.start()] + '_X_CUDA_SRC = ""   # (ab147 probe: XMOE stripped)' + s[j + 3:]
open("sub_v359px.py", "w").write(s)
compile(s, "sub_v359px.py", "exec")
print("sub_v359px.py", len(s.encode()))
PY
python3 dev/make_ab288.py sub_v359px.py sub_ab147.py ${REPS:-120} 0 '{"_D1K": 0}' '[("B2", {}), ("A2", {"_D1K": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab147.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 1", 1, 1)]""")
open("sub_ab147.py", "w").write(s)
compile(s, "sub_ab147.py", "exec")
n = len(s.encode())
print("sub_ab147.py", n, "bytes; Apache", s.count("Apache"), "keell", s.count("keell0renz"))
assert n < 1_000_000
PY
