#!/bin/bash
# ab133: v338 LV8 (verify-1 sliding attention on the attention session's lean8s, in-layer PDL split) off (A) vs on (B, B2);
# verify 1 (+ decode 1 as an untouched control).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v338r.py sub_ab133.py ${REPS:-60} 0 '{"_LV8": 0}' '[("B2", {}), ("A2", {"_LV8": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab133.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 1", 1, 8), ("decode 1", 1, 1)]""")
open("sub_ab133.py", "w").write(s)
compile(s, "sub_ab133.py", "exec")
print("sub_ab133.py", len(s.encode()), "bytes")
PY
