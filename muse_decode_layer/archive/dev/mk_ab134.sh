#!/bin/bash
# ab134: v339 SST (T <= 8 small-state L2 touch by the o-proj side warp during the attention) off (A) vs on (B, B2);
# decode 1 + verify 1 (LV8 on in both).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v339r.py sub_ab134.py ${REPS:-60} 0 '{"_SST": 0}' '[("B2", {}), ("A2", {"_SST": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab134.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 1", 1, 1), ("verify 1", 1, 8)]""")
open("sub_ab134.py", "w").write(s)
compile(s, "sub_ab134.py", "exec")
print("sub_ab134.py", len(s.encode()), "bytes")
PY
