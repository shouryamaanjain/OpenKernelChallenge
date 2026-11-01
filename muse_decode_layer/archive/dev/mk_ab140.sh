#!/bin/bash
# ab140: the Nov 1 T > 8 package on the finalized v349 (v349p): A = all off (= the final6-base behaviour: XMOE without
# SC6W / FCI4 / cepi / pacing / warp-parallel ranges / YBF / MFIN, bnd5, bf16 o-proj at T 9..32) vs B / B2 = all on;
# A2 = replicate of A; Bnm = all on but MFIN (lfin kernel); Bo = all on + the 12-bit o-proj at T 9..32 (_OPCM 1).
# Loads verify 32 / verify 16 / decode 32 / decode 16. lean8s dropped from the probe file (size; v1 not timed).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
BASE=${BASE:-sub_v349p.py}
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
open("/tmp/claude-1000/ab140_base.py", "w").write(s)
print("probe base", len(s.encode()))
PY
A='{"_XSC6": 0, "_XFCI": 3, "_XCEPI": 0, "_XPACE": 0, "_XWPR": 0, "_XYBF": 0, "_BND7": 0, "_XMFIN": 0, "_OPCM": 0}'
python3 dev/make_ab288.py /tmp/claude-1000/ab140_base.py sub_ab140.py ${REPS:-60} 0 "$A" "[(\"B2\", {}), (\"A2\", $A), (\"Bnm\", {\"_XMFIN\": 0}), (\"Bo\", {\"_OPCM\": 1})]" '()'
python3 - <<'PY'
s = open("sub_ab140.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1), ("decode 16", 16, 1)]""")
old = "_XSC6_BOTH = int(os.environ.get(\"MUSE_XSC6_BOTH\", \"0\"))"
assert s.count(old) == 1
s = s.replace(old, "_XSC6_BOTH = 1")
old = "_X_PRE = ()"
assert s.count(old) == 1
s = s.replace(old, '_X_PRE = ({"_XSC6": 0, "_XFCI": 3, "_XCEPI": 0, "_XPACE": 0, "_XWPR": 0, "_XYBF": 0, "_XMFIN": 0}, {"_XMFIN": 0})')
open("sub_ab140.py", "w").write(s)
compile(s, "sub_ab140.py", "exec")
n = len(s.encode())
print("sub_ab140.py", n, "bytes; Apache", s.count("Apache"))
assert n < 1_000_000
PY
