#!/bin/bash
# ab158 (one merged H200 check: the account queue serves ~1 job / 30-60 min): v383 build with v375h's knobs.
# A / A2 = v375h (HS on, G3 (1, 16), M8XB off); B = M8XB (T = 1 x row by bulk copy before the weights);
# C = HS off (A7 at every decode-full B: re-checks v375's HS on the H200); D = G3_BATCHES (1, 16, 32) (verify 32 sliding
# on attn8g3); E = M8XB + G3_32. Loads: decode 1 (B / E), decode 16 / 32 (C), verify 32 (D / E).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/build_v383.py sub_v375r.py sub_v383.py > /dev/null
python3 dev/set_knobs.py sub_v383.py sub_v383p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v383p.py sub_ab158.py ${REPS:-120} 0 '{"_M8XB": 0}' '[("C", {"_M8XB": 0, "_A_HSORT": 0}), ("D", {"_M8XB": 0, "G3_BATCHES": (1, 16, 32)}), ("E", {"_M8XB": 1, "G3_BATCHES": (1, 16, 32)}), ("A2", {"_M8XB": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab158.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("decode 32", 32, 1), ("decode 16", 16, 1), ("decode 1", 1, 1)]""")
open("sub_ab158.py", "w").write(s)
compile(s, "sub_ab158.py", "exec")
PY
python3 dev/drop_src.py sub_ab158.py PX_SRC > /dev/null
python3 -c "
s = open('sub_ab158.py').read(); print('sub_ab158.py', len(s.encode()), 'bytes; keell', s.count('keell0renz'), 'Apache', s.count('Apache'))"
