#!/bin/bash
# ab162 (local): v386 PF1 (T = 1 first boundary folded into the pooler) on top of XB + FR. A / A2 = PF1 0; B / B2 = PF1 1.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v386.py sub_v386p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v386p.py sub_ab162.py ${REPS:-120} 0 '{"_PF1": 0}' '[("A2", {"_PF1": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab162.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 1", 1, 1), ("verify 1", 1, 8)]""")
open("sub_ab162.py", "w").write(s)
PY
python3 dev/drop_src.py sub_ab162.py PX_SRC > /dev/null
python3 -c "
s = open('sub_ab162.py').read(); print('sub_ab162.py', len(s.encode()))"
