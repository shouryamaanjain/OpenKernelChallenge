#!/bin/bash
# ab143: v355 K2O for T <= 8 (sk2 o-proj at decode 1 / verify 1; _K2O_MINT 1) vs off (A: _K2O_MINT 9 = the bf16 wgemm
# o-proj below 9 tokens); B, B2, A2. Loads decode 1 / verify 1.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v355r.py /tmp/claude-1000/v355p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2' | tail -1
python3 dev/make_ab288.py /tmp/claude-1000/v355p.py sub_ab143.py ${REPS:-60} 0 '{"_K2O_MINT": 9}' '[("B2", {}), ("A2", {"_K2O_MINT": 9})]' '()'
python3 - <<'PY'
s = open("sub_ab143.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 1", 1, 8), ("decode 1", 1, 1)]""")
open("sub_ab143.py", "w").write(s)
compile(s, "sub_ab143.py", "exec")
n = len(s.encode())
print("sub_ab143.py", n, "bytes; Apache", s.count("Apache"))
assert n < 1_000_000
PY
