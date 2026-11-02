#!/bin/bash
# ab161 (local): v385 LFPF (lfin L2-prefetches s1 for the cuBLAS-preceded bnd7 #2 at T > 128) vs off. Loads: verify 32.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v385.py sub_v385p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v385p.py sub_ab161.py ${REPS:-120} 0 '{"_LFPF": 0}' '[("A2", {"_LFPF": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab161.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8)]""")
open("sub_ab161.py", "w").write(s)
compile(s, "sub_ab161.py", "exec")
PY
python3 dev/drop_src.py sub_ab161.py PX_SRC > /dev/null
python3 -c "
s = open('sub_ab161.py').read(); print('sub_ab161.py', len(s.encode()))"
