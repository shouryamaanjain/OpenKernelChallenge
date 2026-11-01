#!/bin/bash
# ab141: v351 K2 (keell0renz sk2 12-bit row-owner GEMVs for 8 < T <= 32: qkv T 17..32, o-proj, unpooler) off (A = v350
# behaviour) vs all on (B, B2); A2 replicate; Bq = K2 without the qkv; Bu = K2 without the unpooler. Loads decode 32 /
# decode 16 / verify 1 (T 8: untouched control). The probe file drops lean8s and moe8 (size: T = 1 / v1 sliding not timed).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v351x.py /tmp/claude-1000/v351xp.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2' | tail -1
python3 dev/k2probe_base.py /tmp/claude-1000/v351xp.py /tmp/claude-1000/ab141_base.py
A='{"_K2Q": 0, "_K2O": 0, "_K2U": 0}'
python3 dev/make_ab288.py /tmp/claude-1000/ab141_base.py sub_ab141.py ${REPS:-60} 0 "$A" "[(\"B2\", {}), (\"A2\", $A), (\"Bq\", {\"_K2Q\": 0}), (\"Bu\", {\"_K2U\": 0})]" '()'
python3 - <<'PY'
import re
s = open("sub_ab141.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("decode 16", 16, 1)]""")
for k in ("_K2Q", "_K2O", "_K2U"):   # B = all on
    s, n = re.subn(r'^%s = int\(os\.environ\.get\("MUSE_%s", "0"\)\)' % (k, k[1:]), '%s = 1' % k, s, flags=re.M)
    assert n == 1, k
open("sub_ab141.py", "w").write(s)
compile(s, "sub_ab141.py", "exec")
n = len(s.encode())
print("sub_ab141.py", n, "bytes; Apache", s.count("Apache"), "keell0renz", s.count("keell0renz"))
assert n < 1_000_000
PY
