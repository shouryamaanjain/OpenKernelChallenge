#!/bin/bash
# ab137: v343 LF2 (XMOE combine lfin: two tokens per 1024-thread CTA above 132 tokens = one wave at T 256) off (A) vs on
# (B, B2); verify 32 (+ verify 16 as an untouched control: 128 tokens stay one per CTA).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v343r.py sub_ab137.py ${REPS:-30} 0 '{"_X_LF2": 0}' '[("B2", {}), ("A2", {"_X_LF2": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab137.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8)]""")
open("sub_ab137.py", "w").write(s)
compile(s, "sub_ab137.py", "exec")
print("sub_ab137.py", len(s.encode()), "bytes")
PY
