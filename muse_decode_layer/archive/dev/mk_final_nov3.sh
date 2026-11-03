#!/bin/bash
# Nov 3 evening final: final28 chain + RT (v424 tables) [+ XR (v430 XREL)], knobs from tonight's H200 verdicts (SW dropped: no-op)
# (EP / v427 EREL + PFL2 dropped: H200 xlab81 loses).
# env: OUT (sub_finalNN.py), UNPRD (8 = wq at T 9..16 [ab209], 16 = rd), XFC / XFW (XFIRST [ab208]), XGATHC (ab206),
#      MINT (_XEFIN_MINT [ab207]: 129 / 65 / 9999), XEREL / XPFL2 (ab218), TABLES (python dict literal for _XRTC, ab218)
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${OUT:-sub_final33.py}
NOSC6=1 OGF=1 FP=1 MG=1 M8S=1 M8D=1 M8R=1 DRYR=0 CXB=1 CDRY=2 FASTR=1 GC=1 EF=1 XF=1 UW=1 RT=1 EP=0 SW=0 XR=${XR:-0} XMINT=${XMINT:-17} MPF=${MPF:-0} MPFR=${MPFR:-1} CD=${CD:-0} CDR=${CDR:-1} CDRT=${CDRT:-1} UN=${UN:-0} UNP=${UNP:-2} LT=${LT:-0} LTSW=${LTSW:-1} MP=${MP:-0} MPT=${MPT:-9} EPK=${EPK:-0} XEP=${XEP:-1} SL=${SL:-0} SL2=${SL2:-0} ZF=${ZF:-0} UZK=${UZK:-4} UFL=${UFL:-0} ETT=${ETT:-16} PC8T=${PC8T:-16} OGT=${OGT:-8} OGRID16=${OGRID16:-116} \
  UNPRD=${UNPRD:-8} XFC=${XFC:-1} XFW=${XFW:-1} XGATHC=${XGATHC:-1} MOEWAD=${MOEWAD:-0} \
  bash dev/mk_final18.sh $OUT > /dev/null
python3 - "$OUT" "${MINT:-129}" "${TABLES:-{\}}" <<'PY'
import sys, ast
f, mint, tables = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(f).read()
old = [l for l in s.split("\n") if l.startswith("_XEFIN_MINT = int(os.environ.get(\"MUSE_XEFIN_MINT\", ")]
assert len(old) == 1
new = '_XEFIN_MINT = int(os.environ.get("MUSE_XEFIN_MINT", "%s"))' % mint + old[0][old[0].index(")) ") + 2:]
s = s.replace(old[0], new)
t = ast.literal_eval(tables)
assert isinstance(t, dict) and all(b in (0, 1, 2, 3) and len(v) == 2 and all(len(x) == 8 and all(1 <= c <= 255 for c in x) for x in v) for b, v in t.items())
o2 = [l for l in s.split("\n") if l.startswith("_XRTC = {}   # v424")]
assert len(o2) == 1
s = s.replace(o2[0], "_XRTC = " + repr(t) + "   # v424: H200 in-layer tables (Nov 3 evening)")
open(f, "w").write(s)
compile(s, f, "exec")
n = len(s.encode()); assert n < 1_000_000 and "keell0renz" not in s
print(f, n, "bytes; _XEFIN_MINT", mint, "; _XRTC", t)
PY
grep -E "^_XXREL =|^_MOEWAD|^_UNP_RDMAX|^_XFIRST_C|^_XFIRST_W|^_XGATHC =|^_XEREL|^_XPFL2 =|^_XEFIN_MINT" $OUT | cut -c1-90
