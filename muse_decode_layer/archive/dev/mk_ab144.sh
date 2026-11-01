#!/bin/bash
# ab144: bnd7 (our T > 32 register-row boundaries) off (A: bnd5) vs on (B, B2); A2 replicate. Base v356 = v338 + bnd7 only
# (no competitor-derived code). Loads verify 32 / verify 16 (the only loads with T > 32).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v356p.py sub_ab144.py ${REPS:-60} 0 '{"_BND7": 0}' '[("B2", {}), ("A2", {"_BND7": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab144.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8)]""")
open("sub_ab144.py", "w").write(s)
compile(s, "sub_ab144.py", "exec")
n = len(s.encode())
print("sub_ab144.py", n, "bytes; Apache", s.count("Apache"), "keell", s.count("keell0renz"))
assert n < 1_000_000
PY
