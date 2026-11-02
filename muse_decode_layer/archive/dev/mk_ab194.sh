#!/bin/bash
# ab194: H200 in-job A/B of MPL2 (v409, the moe session's multi-pass L2 retention in the sibling's MPASS builds: our
# d16 bucket) and of the sibling A path (MPASS + MPL2, _MOEV 5) at T 17..32 instead of XMOE (moe session's suggestion:
# in-layer d32 = 10 experts / ~55 routes, closer to their d16 regime). A / A2 = MPL2 off (final20f behaviour),
# B / B2 = MPL2 on, C = MPL2 on + _XMOE_MINT 33 + _MOEV 5. Loads: decode 32, decode 16, verify 1 (control, no MPASS).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
NOSC6=1 OGF=1 FP=1 MPL=1 bash dev/mk_final18.sh sub_final21m.py > /dev/null
python3 dev/set_knobs.py sub_v405u.py sub_v409nk.py "_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=0,_A_HSORT=1,_PSS16=2,_OGRID_FULL=1,_S1R=1,_XFINPP=1,_MPL2=1" > /dev/null
sed -i 's/^_AB_MOE_PRE = \[\]   # v409/_AB_MOE_PRE = [(16, 2, 0), (32, 5, 1)]   # v409/' sub_v409nk.py
grep -q "^_AB_MOE_PRE = \[(16, 2, 0), (32, 5, 1)\]" sub_v409nk.py
python3 dev/make_ab288.py sub_v409nk.py sub_ab194.py ${REPS:-120} 0 '{"_MPL2": 0}' '[("C", {"_XMOE_MINT": 33, "_MOEV": 5}), ("A2", {"_MPL2": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab194.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("decode 16", 16, 1), ("verify 1", 1, 8)]""")
open("sub_ab194.py", "w").write(s)
compile(s, "sub_ab194.py", "exec")
PY
python3 -c "
s = open('sub_ab194.py').read(); n = len(s.encode()); print('sub_ab194.py', n, 'bytes; keell', s.count('keell0renz')); assert n < 1000000"
