#!/bin/bash
# final45 = final44 + the H200-confirmed steps. env flags (0/1): PER PP Q6 P6 AXDEF M8ER FX. usage: OUT=sub_final45.py PER=1 ... bash dev/mk_final45.sh
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_final45.py}
cp sub_final44.py /tmp/f45_0.py
cur=/tmp/f45_0.py
step() { python3 "$1" $cur ${cur%.py}x.py > /dev/null; cur=${cur%.py}x.py; }
step dev/build_v472.py   # always (nearby-shape fix)
[ "${PP:-0}" = "1" ] && step dev/build_v465.py
[ "${PER:-0}" = "1" ] && step dev/build_v464.py
[ "${RWARM:-0}" = "1" ] && step dev/build_v473.py
[ "${AXDEF:-0}" = "1" ] && step dev/build_v467.py
[ "${M8ER:-0}" = "1" ] && step dev/build_v455.py
[ "${FX:-0}" = "1" ] && step dev/build_v469.py
python3 - "$cur" "$OUT" "${TABLES23:-}" <<PY
import sys, re, ast
src, out = sys.argv[1:3]
tab23 = sys.argv[3] if len(sys.argv) > 3 else ""
s = open(src).read()
def knob(name, val):
    global s
    pat = re.compile(r'^(' + re.escape(name) + r' = int\(os\.environ\.get\("MUSE_[A-Z0-9_]+", ")([^"]*)("\)\))', re.M)
    assert len(pat.findall(s)) == 1, name
    s = pat.sub(lambda m: m.group(1) + str(val) + m.group(3), s)
if "${PER:-0}" == "1": knob("_PER", 1)
if "${PP:-0}" == "1": knob("_PPAIR", 32)
if "${Q6:-0}" == "1": knob("_PSS16", 10)
if "${P6:-0}" == "1": knob("_PSS", 2)
if "${AXDEF:-0}" == "1": knob("_XAXDEF", 1)
if "${RWARM:-0}" == "1": knob("_XRWARM", 1)
if "${M8ER:-0}" == "1": knob("_M8ER", 1)
if "${FX:-0}" == "1": knob("_A_FX", 1)
if tab23:
    t = ast.literal_eval(tab23)
    assert set(t) <= {1, 2, 3} and all(len(v) == 2 and all(len(x) == 8 for x in v) for v in t.values())
    o = [l for l in s.split("\\n") if l.startswith("_XRTC = {0: ")]
    assert len(o) == 1, len(o)
    d = ast.literal_eval(o[0].split("=", 1)[1].split("#")[0].strip()); d.update(t)
    s = s.replace(o[0], "_XRTC = " + repr(d) + "   # v424 + Nov 4 buckets 2 / 3 (ab289)")
compile(s, out, "exec")
n = len(s.encode()); assert n < 1_000_000, n
open(out, "w").write(s)
print(out, n, "bytes")
PY
