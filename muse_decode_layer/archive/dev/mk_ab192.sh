#!/bin/bash
# ab192: H200 in-job A/B of FINPP (v408: the moe session's WGS split-unit finisher pipelining) in the XMOE embed, on the
# final20 code (final19a knobs + QLA + FINPP). A / A2 = FINPP off, B / B2 = FINPP on; both XMOE variants are compiled in
# prepare's parallel phase (_XFINPP_PRE 1). Loads: verify 32 / verify 16 / decode 32 (XMOE), decode 16 = control.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
NOSC6=1 OGF=1 FP=1 bash dev/mk_final18.sh sub_final20f.py > /dev/null
python3 dev/set_knobs.py sub_v405u.py sub_v408nk.py "_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=0,_A_HSORT=1,_PSS16=2,_OGRID_FULL=1,_S1R=1,_XFINPP=1,_XFINPP_PRE=1" > /dev/null
python3 dev/make_ab288.py sub_v408nk.py sub_ab192.py ${REPS:-120} 0 '{"_XFINPP": 0}' '[("A2", {"_XFINPP": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab192.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1), ("decode 16", 16, 1)]""")
open("sub_ab192.py", "w").write(s)
compile(s, "sub_ab192.py", "exec")
PY
python3 -c "
s = open('sub_ab192.py').read(); n = len(s.encode()); print('sub_ab192.py', n, 'bytes; keell', s.count('keell0renz'), 'Apache', s.count('Apache')); assert n < 1000000"
