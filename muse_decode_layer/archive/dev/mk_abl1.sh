#!/bin/bash
# abl1 (LOCAL ONLY, timing-only, wrong results for S*): critical-path cost of the small-T tail kernels.
# A = production; S4 = no final boundary; S8 = no unpooler; S12 = neither. Loads decode 1 / verify 1 / decode 16.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/build_abl.py sub_v375r.py sub_v375abl.py > /dev/null
python3 dev/set_knobs.py sub_v375abl.py sub_v375ablp.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v375ablp.py sub_abl1.py ${REPS:-60} 0 '{}' '[("S4", {"_SKIP": 4}), ("S8", {"_SKIP": 8}), ("S12", {"_SKIP": 12}), ("A2", {})]' '()'
python3 - <<'PY'
s = open("sub_abl1.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 1", 1, 1), ("verify 1", 1, 8), ("decode 16", 16, 1)]""")
open("sub_abl1.py", "w").write(s)
compile(s, "sub_abl1.py", "exec")
print("sub_abl1.py", len(s.encode()))
PY
