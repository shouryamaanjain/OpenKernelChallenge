#!/bin/bash
# ab165 (the single merged H200 check for Nov 2; the account queue serves ~1 job / 30-60 min): v388 build.
# ab172 = ab165 + OG8: A / A2 = v375h behaviour; B = v391 defaults = XB + FR + QWQ + OG8 (1 < T <= 8 sliding o-proj grid 132);
# old note: B = moe8 XB + FR (T = 1 x row in shared memory + routing /
# pre-expert norm inside moe8, no moeprep); C = HS off (A7 at every decode-full B: re-checks v375's HS); D = G3_BATCHES
# (1, 16, 32) (verify 32 sliding on attn8g3); E = XB + FR without QWQ / OG8 (B / E at d32 = QWQ, at v1 = OG8). Loads + verify 1. Loads: verify 32 (D), decode 32 / 16 (C), decode 1 (B / E).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/build_v383.py sub_v375r.py sub_v383.py > /dev/null
python3 dev/build_v384.py sub_v383.py sub_v384.py > /dev/null
python3 dev/build_v388.py sub_v384.py sub_v388.py > /dev/null
python3 dev/build_v391.py sub_v388.py sub_v391.py > /dev/null
python3 dev/set_knobs.py sub_v391.py sub_v391p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v391p.py sub_ab172.py ${REPS:-120} 0 '{"_M8XB": 0, "_M8FR": 0, "_QWQ": 0, "_OGRID8": 0}' '[("C", {"_M8XB": 0, "_M8FR": 0, "_QWQ": 0, "_OGRID8": 0, "_A_HSORT": 0}), ("D", {"_M8XB": 0, "_M8FR": 0, "_QWQ": 0, "_OGRID8": 0, "G3_BATCHES": (1, 16, 32)}), ("E", {"_QWQ": 0, "_OGRID8": 0}), ("A2", {"_M8XB": 0, "_M8FR": 0, "_QWQ": 0, "_OGRID8": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab172.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("decode 32", 32, 1), ("decode 16", 16, 1), ("decode 1", 1, 1), ("verify 1", 1, 8)]""")
open("sub_ab172.py", "w").write(s)
compile(s, "sub_ab172.py", "exec")
PY
python3 dev/drop_src.py sub_ab172.py PX_SRC > /dev/null
python3 -c "
s = open('sub_ab172.py').read(); n = len(s.encode()); print('sub_ab172.py', n, 'bytes; keell', s.count('keell0renz'), 'Apache', s.count('Apache')); assert n < 1000000"
