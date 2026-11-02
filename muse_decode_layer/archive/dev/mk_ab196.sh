#!/bin/bash
# ab196: H200 in-job A/B of PQ0 (v411: q_len-8 attention with ONE FP8 query plane, as FA3 / the rules allow, for B >= 16;
# PQ=1 kept below). A / A2 = PQ0 off (final21g behaviour), B / B2 = PQ0 at B >= 16 (both attention modules prebuilt).
# Loads: verify 32, verify 16 (affected), verify 1 (control: B = 1 stays PQ=1).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
NOSC6=1 OGF=1 FP=1 MG=1 PQ0=1 bash dev/mk_final18.sh sub_final22p.py > /dev/null
python3 dev/set_knobs.py sub_v405u.py sub_v411nk.py "_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=1,_A_HSORT=1,_PSS16=2,_OGRID_FULL=1,_S1R=1,_XFINPP=1,_A_PQ0_MINB=16,_A_PQ0_PRE=1" > /dev/null
python3 dev/make_ab288.py sub_v411nk.py sub_ab196.py ${REPS:-120} 0 '{"_A_PQ0_MINB": 0}' '[("A2", {"_A_PQ0_MINB": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab196.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("verify 1", 1, 8)]""")
open("sub_ab196.py", "w").write(s)
compile(s, "sub_ab196.py", "exec")
PY
python3 -c "
s = open('sub_ab196.py').read(); n = len(s.encode()); print('sub_ab196.py', n, 'bytes; keell', s.count('keell0renz')); assert n < 1000000"
