#!/bin/bash
# abl2 (LOCAL ONLY, timing-only): critical-path cost of bnd4 #1 at d1 / v1 (S1 drops it; the pooler reads stale h).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/build_abl.py sub_v375r.py sub_v375abl.py > /dev/null
python3 dev/set_knobs.py sub_v375abl.py sub_v375ablp.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v375ablp.py sub_abl2.py ${REPS:-60} 0 '{}' '[("S1", {"_SKIP": 1}), ("A2", {})]' '()'
python3 - <<'PY'
s = open("sub_abl2.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 1", 1, 1), ("verify 1", 1, 8)]""")
open("sub_abl2.py", "w").write(s)
PY
python3 dev/drop_src.py sub_abl2.py PX_SRC > /dev/null
