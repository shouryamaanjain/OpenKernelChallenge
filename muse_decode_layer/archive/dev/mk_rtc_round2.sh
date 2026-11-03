#!/bin/bash
# Round-2 RTC table probe (H200) after ab218: VARS = python list of (name, {bucket: (A8, B8)}) literals;
# base sub_v429nk.py; loads LOADS (default d32 + v16 + v32). usage: OUT=sub_ab224.py VARS='[...]' bash dev/mk_rtc_round2.sh
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_ab224.py}
EXTRA=$(python3 -c "
import ast, sys
v = ast.literal_eval('''$VARS''')
print(repr([(n, {'_XRTC': t}) for n, t in v] + [('A2', {'_XRTC': {}})]))")
python3 dev/make_ab288.py sub_v429nk.py $OUT ${REPS:-200} 0 '{"_XRTC": {}}' "$EXTRA" '()' > /dev/null
python3 - "$OUT" "${LOADS:-decode 32,verify 16,verify 32}" <<'PY'
import sys
f, loads = sys.argv[1], sys.argv[2].split(",")
s = open(f).read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
m = {"decode 1": 1, "decode 16": 16, "decode 32": 32, "verify 1": 1, "verify 16": 16, "verify 32": 32}
sh = ", ".join(f'("{l}", {m[l]}, {8 if l.startswith("verify") else 1})' for l in loads)
s = s.replace(old, f"    shapes = [{sh}]")
open(f, "w").write(s); compile(s, f, "exec")
n = len(s.encode()); print(f, n, "bytes"); assert n < 1000000
PY
