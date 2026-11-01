#!/bin/bash
# ab138: keell0renz-derived T > 16 changes on the finalized v347 (v347k): A = all off (= final6 base behaviour: XMOE without
# SC6W / FCI4 / cepi / pacing / warp-parallel ranges, fp32 ybuf, bnd5) vs B / B2 = all on; Bm = MoE knobs only (bnd5),
# Bb = bnd7 only; A2 = replicate of A. Loads verify 32 / verify 16 / decode 32 (XMOE + bnd7 shapes).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
BASE=${BASE:-sub_v347k.py}
python3 - "$BASE" <<'PY'
import sys
s = open(sys.argv[1]).read()
i = s.index("if (p.lfin) return;")
j = s.index("DBG(5);\n}\n}", i)
s = s[:i] + "if (!p.lfin) __trap();\n}\n}" + s[j + len("DBG(5);\n}\n}"):]   # probe: XMOE in-kernel final pass is dead with LFIN
open("/tmp/claude-1000/ab138_base.py", "w").write(s)
print("stripped base", len(s.encode()))
PY
A='{"_XSC6": 0, "_XFCI": 3, "_XCEPI": 0, "_XPACE": 0, "_XWPR": 0, "_XYBF": 0, "_BND7": 0}'
AM='{"_XSC6": 0, "_XFCI": 3, "_XCEPI": 0, "_XPACE": 0, "_XWPR": 0, "_XYBF": 0}'
python3 dev/make_ab288.py /tmp/claude-1000/ab138_base.py sub_ab138.py ${REPS:-60} 0 "$A" "[(\"B2\", {}), (\"A2\", $A), (\"Bm\", {\"_BND7\": 0}), (\"Bb\", $AM)]" '()'
python3 - <<'PY'
s = open("sub_ab138.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1)]""")
old = "_XSC6_BOTH = int(os.environ.get(\"MUSE_XSC6_BOTH\", \"0\"))"
assert s.count(old) == 1
s = s.replace(old, "_XSC6_BOTH = 1")
old = "_X_PRE = ()"
assert s.count(old) == 1
s = s.replace(old, '_X_PRE = ({"_XSC6": 0, "_XFCI": 3, "_XCEPI": 0, "_XPACE": 0, "_XWPR": 0, "_XYBF": 0},)')
open("sub_ab138.py", "w").write(s)
compile(s, "sub_ab138.py", "exec")
n = len(s.encode())
print("sub_ab138.py", n, "bytes; Apache", s.count("Apache"))
assert n < 1_000_000
PY
