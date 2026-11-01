#!/bin/bash
# v360 = v359 with moe8 dropped (D1K at T = 1 is its only user once _D1K = 1): _MOE8 0, MOE8_SRC emptied -> fits 1 MB
# with XMOE kept. Output: sub_v360r.py (release, defaults as v359r).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v359r.py sub_v360r.py '_MOE8=0'
python3 - <<'PY'
import re
s = open("sub_v360r.py").read()
for name in ("MOE8_SRC",):
    m = re.search(r'^' + name + r' = r"""', s, re.M)
    j = s.index('"""', m.end())
    s = s[:m.start()] + name + ' = ""   # (v360: moe8 dropped; D1K runs T = 1)' + s[j + 3:]
open("sub_v360r.py", "w").write(s)
compile(s, "sub_v360r.py", "exec")
n = len(s.encode())
print("sub_v360r.py", n)
assert n < 1_000_000
PY
