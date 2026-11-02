#!/bin/bash
# ab190 (rebuilt 11:55 UTC): H200 in-job A/B of S1R only, on the final18n code (v397 + QLF + S1R + trim + unif, no SC6).
# SC6 dropped from the probe: its non-SC6 twin builds pushed a cold prepare to 270 s (> the probe's 262 s budget), and the
# grid-92 H200 emulation already ranks SC6 neutral / worse. A / A2 = S1R off, B / B2 = S1R on; decode 32 = control (T 32: bnd4).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
NOSC6=1 bash dev/mk_final18.sh sub_final18n.py > /dev/null
python3 dev/set_knobs.py sub_v405u.py sub_v405nk.py "_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=0,_A_HSORT=1,_PSS16=2,_OGRID_FULL=0" > /dev/null
python3 dev/make_ab288.py sub_v405nk.py sub_ab190.py ${REPS:-120} 0 '{"_S1R": 0}' '[("A2", {"_S1R": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab190.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1)]""")
open("sub_ab190.py", "w").write(s)
compile(s, "sub_ab190.py", "exec")
PY
python3 -c "
s = open('sub_ab190.py').read(); n = len(s.encode()); print('sub_ab190.py', n, 'bytes; keell', s.count('keell0renz'), 'Apache', s.count('Apache')); assert n < 1000000"
