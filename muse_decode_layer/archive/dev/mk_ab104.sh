#!/bin/bash
# ab104: XMOE (alygg77's public MoE kernel for T > 32) vs the sibling, same run, v16 / v32 only, search off (pinned picks).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v292r.py sub_ab104.py ${REPS:-30} 0 '{"_XMOE": 0}' '[("Bnp", {"_X_PDL": False}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab104.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8)]""")
open("sub_ab104.py", "w").write(s)
print("sub_ab104.py", len(s.encode()), "bytes")
PY
