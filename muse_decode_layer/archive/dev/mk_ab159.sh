#!/bin/bash
# ab159: v384 moe8 FR (T = 1 routing + pre-expert norm inside moe8, no moeprep) on top of v383 XB.
# A / A2 = v375h (_M8XB 0, _M8FR 0); B = XB only; C = XB + FR (defaults). Loads: decode 1 + verify 1 control.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/build_v383.py sub_v375r.py sub_v383.py > /dev/null
python3 dev/build_v384.py sub_v383.py sub_v384.py > /dev/null
python3 dev/set_knobs.py sub_v384.py sub_v384p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v384p.py sub_ab159.py ${REPS:-120} 0 '{"_M8XB": 0, "_M8FR": 0}' '[("C", {}), ("A2", {"_M8XB": 0, "_M8FR": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab159.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 1", 1, 1), ("verify 1", 1, 8)]""")
# B = XB only
s = s.replace('("B", None, {})', '("B", None, {"_M8FR": 0})')
open("sub_ab159.py", "w").write(s)
compile(s, "sub_ab159.py", "exec")
PY
python3 dev/drop_src.py sub_ab159.py PX_SRC > /dev/null
python3 -c "
s = open('sub_ab159.py').read(); print('sub_ab159.py', len(s.encode()), 'bytes; keell', s.count('keell0renz'))"
