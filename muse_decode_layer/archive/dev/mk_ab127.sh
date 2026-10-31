#!/bin/bash
# ab127: pooler (wgemmc) pre-wait prefetch depth at 8 < T <= 32 on the H200: A = default _PREW 4, Bp6 / Bp8 / Bp10; d16 / d32.
# Local H100: insensitive (+-0.4 us). alygg77's H200 chain had the d16 pooler at +16.4 us vs our +18.7.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v331p.py sub_ab127.py ${REPS:-30} 0 '{}' '[("Bp6", {"_PREW": 6}), ("Bp8", {"_PREW": 8}), ("Bp10", {"_PREW": 10})]' '()'
python3 - <<'PY'
s = open("sub_ab127.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 16", 16, 1), ("decode 32", 32, 1)]""")
open("sub_ab127.py", "w").write(s)
print("sub_ab127.py", len(s.encode()), "bytes")
PY
