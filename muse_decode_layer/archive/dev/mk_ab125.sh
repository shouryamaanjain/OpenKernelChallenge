#!/bin/bash
# ab125: o-proj for 8 < T <= 32 on the H200: A = defaults (6-stage ring, prew 6), Bo8 / Bo8b = OP8S (8-stage ring, every
# unit pre-wait; v319: H100 -0.6 us o-proj but attention +1 us), Bp4 = prew 4 (less pre-wait traffic); d32 / d16.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v331p.py sub_ab125.py ${REPS:-30} 0 '{}' '[("Bo8", {"_OP8S": 1}), ("Bo8b", {"_OP8S": 1}), ("Bp4", {"_OPREW": 4})]' '()'
python3 - <<'PY'
s = open("sub_ab125.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("decode 16", 16, 1)]""")
open("sub_ab125.py", "w").write(s)
print("sub_ab125.py", len(s.encode()), "bytes")
PY
