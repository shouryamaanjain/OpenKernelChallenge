#!/bin/bash
# ab191: H200 in-job A/B of attn8ys (attention session's PQ + PDL batched verify-sliding kernel, bit 48) on the final19y
# code (NOSC6, PSS16 2, OGF 1, S1R 1 + v406). A / A2 = _G3WS 0 (attn8g3 at v16 s, attn8g at v32 s), B / B2 = attn8ys.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
NOSC6=1 YS=1 PSS16=2 OGF=1 G3=0 S1R=1 bash dev/mk_final18.sh sub_final19y.py > /dev/null
python3 dev/set_knobs.py sub_v405u.py sub_v406k.py "_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=0,_A_HSORT=1,_PSS16=2,_OGRID_FULL=1,_S1R=1,_PX=0" > /dev/null
grep -q "^_G3WS = " sub_v406k.py
python3 dev/make_ab288.py sub_v406k.py sub_ab191.py ${REPS:-120} 0 '{"_G3WS": 0}' '[("A2", {"_G3WS": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab191.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1)]""")
open("sub_ab191.py", "w").write(s)
compile(s, "sub_ab191.py", "exec")
PY
python3 dev/drop_src.py sub_ab191.py PX_SRC > /dev/null
python3 -c "
s = open('sub_ab191.py').read(); n = len(s.encode()); print('sub_ab191.py', n, 'bytes; keell', s.count('keell0renz'), 'Apache', s.count('Apache')); assert n < 1000000"
