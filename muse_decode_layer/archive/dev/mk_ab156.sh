#!/bin/bash
# ab156: v382 UTAIL (fused T = 1 tail: unpooler slice + final boundary in one kernel after moe8) vs v375's wgemmz + bnd4z.
# A / A2 = _UTAIL 0 (= v375h), B / B2 = _UTAIL 1. Loads: decode 1 (the only load with the z-mode tail) + verify 1 control.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/build_v382.py sub_v375r.py sub_v382.py > /dev/null
python3 dev/set_knobs.py sub_v382.py sub_v382p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v382p.py sub_ab156.py ${REPS:-120} 0 '{"_UTAIL": 0}' '[("A2", {"_UTAIL": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab156.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 1", 1, 1), ("verify 1", 1, 8)]""")
open("sub_ab156.py", "w").write(s)
compile(s, "sub_ab156.py", "exec")
PY
python3 dev/drop_src.py sub_ab156.py PX_SRC > /dev/null
python3 -c "
s = open('sub_ab156.py').read(); print('sub_ab156.py', len(s.encode()), 'bytes; keell', s.count('keell0renz'))"
