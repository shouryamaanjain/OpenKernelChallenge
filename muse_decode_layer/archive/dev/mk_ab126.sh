#!/bin/bash
# ab126: verify attention knobs in-layer on the H200: A = defaults, Bl1 / Bl2 = _A_LTRIG8 1 / 2 (o-proj release point at
# L 8 sliding; 0 = at kernel start), Bq = _A_Q_CREG 112 (attn8q consumer registers, v16 f / v32 f); v1 / v16 / v32.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v331p.py sub_ab126.py ${REPS:-30} 0 '{}' '[("Bl1", {"_A_LTRIG8": 1}), ("Bl2", {"_A_LTRIG8": 2}), ("Bq", {"_A_Q_CREG": 112})]' '()'
python3 - <<'PY'
s = open("sub_ab126.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 1", 1, 8), ("verify 16", 16, 8), ("verify 32", 32, 8)]""")
open("sub_ab126.py", "w").write(s)
print("sub_ab126.py", len(s.encode()), "bytes")
PY
