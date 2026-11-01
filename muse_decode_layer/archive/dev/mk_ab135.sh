#!/bin/bash
# ab135: v340 PRK (the T 9..32 pooler + router in one launch of our UK rd / wq over 4608 rows, fp32 stores) off (A = wgemmc)
# vs on (B, B2); decode 16 / decode 32.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v340r.py sub_ab135.py ${REPS:-40} 0 '{"_PRK": 0}' '[("B2", {}), ("A2", {"_PRK": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab135.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 16", 16, 1), ("decode 32", 32, 1)]""")
open("sub_ab135.py", "w").write(s)
compile(s, "sub_ab135.py", "exec")
print("sub_ab135.py", len(s.encode()), "bytes")
PY
