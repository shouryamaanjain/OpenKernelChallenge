#!/bin/bash
# ab142: v353 K2P (8 < T <= 32 pooler + router in one sk2f launch, bf16 pooled rows into moeprep) off (A: the 12-bit wgemmc
# pooler) vs on (B, B2); A2 replicate. K2 qkv / o / unpooler on in all variants. Loads decode 32 / decode 16.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v353r.py /tmp/claude-1000/v353p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2' | tail -1
python3 dev/make_ab288.py /tmp/claude-1000/v353p.py sub_ab142.py ${REPS:-60} 0 '{"_K2P": 0}' '[("B2", {}), ("A2", {"_K2P": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab142.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("decode 16", 16, 1)]""")
open("sub_ab142.py", "w").write(s)
compile(s, "sub_ab142.py", "exec")
n = len(s.encode())
print("sub_ab142.py", n, "bytes; Apache", s.count("Apache"))
assert n < 1_000_000
PY
