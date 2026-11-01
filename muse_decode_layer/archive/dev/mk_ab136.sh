#!/bin/bash
# ab136: v342 PRK (2-CTA clusters, 5 CTAs / SM) (T 9..16 pooler + router hi / lo in ONE rd launch, 3 bases, ESR 32, fp32 out) off (A = wgemmc) vs on
# (B, B2); decode 16 (+ verify 1 as an untouched control).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v342r.py sub_ab136.py ${REPS:-40} 0 '{"_PRK": 0}' '[("B2", {}), ("A2", {"_PRK": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab136.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 16", 16, 1), ("verify 1", 1, 8)]""")
open("sub_ab136.py", "w").write(s)
compile(s, "sub_ab136.py", "exec")
print("sub_ab136.py", len(s.encode()), "bytes")
PY
