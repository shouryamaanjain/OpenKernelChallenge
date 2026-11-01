#!/bin/bash
# ab139: MFIN (v348: in-kernel XMOE final, no lfin kernel) off (A = v347 behaviour: lfin + YBF + keell knobs + bnd7) vs on
# (B, B2); A2 replicate. Loads verify 32 / verify 16 / decode 32. Size: lean8s (v1 sliding only, not timed or tested here)
# is dropped from the probe file.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
BASE=${BASE:-sub_v348p.py}
python3 - "$BASE" <<'PY'
import sys, re
s = open(sys.argv[1]).read()
i = s.index('LV_SRC = r"""'); j = s.index('"""', i + 13)
s = s[:i] + 'LV_SRC = r"""' + s[j:]
old = "for f in (_load, _attn_mod, _A7__att7, _lv_mod, _moe_mod,"
assert s.count(old) == 1
s = s.replace(old, "for f in (_load, _attn_mod, _A7__att7, _moe_mod,")
s, n = re.subn(r'^_LV8 = int\(os\.environ\.get\("MUSE_LV8", "1"\)\)', '_LV8 = 0', s, flags=re.M)
assert n == 1, n
open("/tmp/claude-1000/ab139_base.py", "w").write(s)
print("probe base", len(s.encode()))
PY
python3 dev/make_ab288.py /tmp/claude-1000/ab139_base.py sub_ab139.py ${REPS:-60} 0 '{"_XMFIN": 0}' '[("B2", {}), ("A2", {"_XMFIN": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab139.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1)]""")
old = "_X_PRE = ()"
assert s.count(old) == 1
s = s.replace(old, '_X_PRE = ({"_XMFIN": 0},)')
open("sub_ab139.py", "w").write(s)
compile(s, "sub_ab139.py", "exec")
n = len(s.encode())
print("sub_ab139.py", n, "bytes; Apache", s.count("Apache"))
assert n < 1_000_000
PY
