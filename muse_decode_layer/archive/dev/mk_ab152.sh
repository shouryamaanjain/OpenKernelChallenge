#!/bin/bash
# ab152: decode full attention (v372 = v369 + the attention session's v467 hidden sort, port bug fixed).
# B / B2 = default v372: B >= 2 on attn_kernel + hidden sort (HS_BIG, fast sorter, hsu 12, SHALLOW_L1), B = 1 on A7;
# A / A2 = A7 at every B (= final11, _A_HSORT 0); C = attn_kernel without sort (deep ring) at every B; D = B, hsu 16.
# Loads: decode 32 / 16 / 1 (sliding unchanged in every variant). PX source dropped (T = 128 only; _PX = 0).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v375r.py sub_v375p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_PX=0,_XMERGEF=0,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v375p.py sub_ab152.py ${REPS:-120} 0 '{"_A_HSORT": 0}' '[("C", {"_A_HSORT": 0, "_A7": 1}), ("D", {"_A_HSU": 16}), ("A2", {"_A_HSORT": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab152.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("decode 16", 16, 1), ("decode 1", 1, 1)]""")
open("sub_ab152.py", "w").write(s)
compile(s, "sub_ab152.py", "exec")
print("sub_ab152.py", len(s.encode()), "bytes; Apache", s.count("Apache"), "keell", s.count("keell0renz"))
PY
python3 dev/drop_src.py sub_ab152.py PX_SRC
