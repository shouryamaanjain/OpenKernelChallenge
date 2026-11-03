#!/bin/bash
# final18 = finalize(unif(trim(v405 = v397 + SC6 + QLF q_len fallback + S1R bnd7 s1 rebuild))) with the final17 knobs (PSS16 / OGF / HS / G3 per tonight's H200 verdicts).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
OUT=${1:-sub_final18.py}
python3 dev/build_v383.py sub_v375r.py sub_v383.py > /dev/null
python3 dev/build_v384.py sub_v383.py sub_v384.py > /dev/null
python3 dev/build_v388.py sub_v384.py sub_v388.py > /dev/null
python3 dev/build_v391.py sub_v388.py sub_v391.py > /dev/null
python3 dev/build_v397.py sub_v391.py sub_v397.py > /dev/null
if [ "${NOSC6:-0}" = "1" ]; then
  cp sub_v397.py sub_v403.py   # no SC6 code at all (NOSC6=1): QLF / S1R apply to v397 directly
else
  python3 dev/build_v403.py sub_v397.py sub_v403.py > /dev/null
fi
python3 dev/build_v404.py sub_v403.py sub_v404.py > /dev/null
python3 dev/build_v405.py sub_v404.py sub_v405.py > /dev/null
if [ "${YS:-0}" = "1" ]; then   # v406: attn8ys (attention session's PQ + PDL verify-sliding kernel)
  python3 dev/build_v406.py sub_v405.py sub_v405y.py > /dev/null && mv sub_v405y.py sub_v405.py
fi
if [ "${QLA:-1}" = "1" ]; then   # v407: q_len not in {1, 8} on A7 pseudo-sequences (validated Nov 2 17:05: sub_final19q)
  python3 dev/build_v407.py sub_v405.py sub_v405q.py > /dev/null && mv sub_v405q.py sub_v405.py
fi
if [ "${M8S:-0}" = "1" ]; then   # v412: moe8 FR start-up (DRYR pre-wait dry routing / CXB consumer-built x)
  python3 dev/build_v412.py sub_v405.py sub_v405s.py > /dev/null && mv sub_v405s.py sub_v405.py
fi
if [ "${M8D:-0}" = "1" ]; then   # v413: moe8 consumer dry-pass mode (_M8CDRY)
  python3 dev/build_v413.py sub_v405.py sub_v405d.py > /dev/null && mv sub_v405d.py sub_v405.py
fi
if [ "${M8R:-0}" = "1" ]; then   # v414: moe8 FR fast routing (redux top-8 + mask tables)
  python3 dev/build_v414.py sub_v405.py sub_v405r4.py > /dev/null && mv sub_v405r4.py sub_v405.py
fi
if [ "${PSR:-0}" = "1" ]; then   # v415: T = 1 routing inside the pooler (routing warp), moe8 tables + first stages pre-wait
  python3 dev/build_v415.py sub_v405.py sub_v405ps.py > /dev/null && mv sub_v405ps.py sub_v405.py
fi
if [ "${PIPE:-0}" = "1" ]; then   # v416: attn8q PIPE (attention session's v529) at verify-full B 16 / 32
  python3 dev/build_v416.py sub_v405.py sub_v405pp.py > /dev/null && mv sub_v405pp.py sub_v405.py
fi
if [ "${FP:-0}" = "1" ]; then   # v408: the moe session's FINPP in the XMOE embed (WGS split-unit finisher pipelining)
  python3 dev/build_v408.py sub_v405.py sub_v405f.py > /dev/null && mv sub_v405f.py sub_v405.py
fi
if [ "${MPL:-0}" = "1" ]; then   # v409: the moe session's MPL2 in the sibling's MPASS builds (+ probe prebuild hooks)
  python3 dev/build_v409.py sub_v405.py sub_v405m.py > /dev/null && mv sub_v405m.py sub_v405.py
fi
if [ "${MG:-0}" = "1" ]; then   # v410: XMOE MERGEF only at T >= 129 (ab195)
  python3 dev/build_v410.py sub_v405.py sub_v405g.py > /dev/null && mv sub_v405g.py sub_v405.py
fi
if [ "${GC:-0}" = "1" ]; then   # v419: the moe session's GATHC (coalesced XMOE x gather)
  python3 dev/build_v419.py sub_v405.py sub_v405gc.py > /dev/null && mv sub_v405gc.py sub_v405.py
fi
if [ "${EF:-0}" = "1" ]; then   # v420: EFIN (moe session) in our XMOE embed: XMOE's own final replaces lfin at T > 64
  python3 dev/build_v420.py sub_v405.py sub_v405ef.py > /dev/null && mv sub_v405ef.py sub_v405.py
fi
if [ "${XF:-0}" = "1" ]; then   # v421: x tiles before the post-wait weight stages (wgemmc / wgemm)
  python3 dev/build_v421.py sub_v405.py sub_v405xf.py > /dev/null && mv sub_v405xf.py sub_v405.py
fi
if [ "${UW:-0}" = "1" ]; then   # v422: unpooler rd / wq threshold knob (_UNP_RDMAX)
  python3 dev/build_v422.py sub_v405.py sub_v405uw.py > /dev/null && mv sub_v405uw.py sub_v405.py
fi
if [ "${RT:-0}" = "1" ]; then   # v424: XMOE stream-K cost tables as launch parameters (RTC, per token bucket)
  python3 dev/build_v424.py sub_v405.py sub_v405rt.py > /dev/null && mv sub_v405rt.py sub_v405.py
fi
if [ "${EP:-0}" = "1" ]; then   # v427: the moe session's EREL / PFL2 in the XMOE embed, run-time switchable (needs RT=1)
  python3 dev/build_v427.py sub_v405.py sub_v405ep.py > /dev/null && mv sub_v405ep.py sub_v405.py
fi
if [ "${SW:-0}" = "1" ]; then   # v428: sibling sparse-W cost factor (wadapt x3/2) as a launch parameter (_MOEWAD)
  python3 dev/build_v428.py sub_v405.py sub_v405sw.py > /dev/null && mv sub_v405sw.py sub_v405.py
fi
if [ "${XR:-0}" = "1" ]; then   # v430: the moe session's XREL (phase-A doneAs releases from a release warp; needs RT=1)
  python3 dev/build_v430.py sub_v405.py sub_v405xr.py > /dev/null && mv sub_v405xr.py sub_v405.py
fi
if [ "${GR:-0}" = "1" ]; then   # v429: XMOE grid knob (_XGRID, needs RT=1)
  python3 dev/build_v429.py sub_v405.py sub_v405gr.py > /dev/null && mv sub_v405gr.py sub_v405.py
fi
if [ "${LK:-0}" = "1" ]; then   # v426: lockstep placement of a > 64-token expert's XMOE jobs (needs RT=1; not with GP)
  python3 dev/build_v426.py sub_v405.py sub_v405lk.py > /dev/null && mv sub_v405lk.py sub_v405.py
fi
if [ "${GP:-0}" = "1" ]; then   # v425: interleave a > 64-token expert's XMOE fat jobs (weights read once; needs RT=1)
  python3 dev/build_v425.py sub_v405.py sub_v405gp.py > /dev/null && mv sub_v405gp.py sub_v405.py
fi
if [ "${ZF:-0}" = "1" ]; then   # v432-v435: bnd4 early trigger T <= _BND4_ETT, front-loaded T <= 8 unpoolers (_UZK z-mode, _UFL plain), o-proj grid _OGRID16 for T <= _OGT
  for b in 432 433 434 435; do python3 dev/build_v$b.py sub_v405.py sub_v405zf.py > /dev/null && mv sub_v405zf.py sub_v405.py; done
fi
if [ "${CD:-0}" = "1" ]; then   # v445: cooperative drain of the last split-K segment (wgemm / wgemmc)
  python3 dev/build_v445.py sub_v405.py sub_v405cd.py > /dev/null && mv sub_v405cd.py sub_v405.py
fi
if [ "${UN:-0}" = "1" ]; then   # v448: unpace the paced pre-wait prefetch at the PDL wait (needs CD=1: shares the cdr word)
  python3 dev/build_v448.py sub_v405.py sub_v405un.py > /dev/null && mv sub_v405un.py sub_v405.py
fi
if [ "${EPK:-0}" = "1" ]; then   # v458: moe session EPIPK + EPIRCP in the embedded WGS kernel (runtime switch)
  python3 dev/build_v458.py sub_v405.py sub_v405epk.py 1>&2 && mv sub_v405epk.py sub_v405.py
fi
if [ "${SL:-0}" = "1" ]; then   # slim1: drop the dead OWARM wgemmw path
  python3 dev/build_slim1.py sub_v405.py sub_v405sl.py > /dev/null && mv sub_v405sl.py sub_v405.py
fi
if [ "${SL2:-0}" = "1" ]; then   # slim2: dead _QWC / _OPC / _OP8S paths + their prepare-time compressions
  python3 dev/build_slim2.py sub_v405.py sub_v405s2.py 1>&2 && mv sub_v405s2.py sub_v405.py
fi
if [ "${MP:-0}" = "1" ]; then   # v457: 256-thread moeprep CTAs at T >= _MP256 (fit beside the T 9-32 pooler)
  python3 dev/build_v457.py sub_v405.py sub_v405mp.py > /dev/null && mv sub_v405mp.py sub_v405.py
fi
if [ "${LT:-0}" = "1" ]; then   # v449: sliding-layer decode attention triggers the o-proj before its PDL wait
  python3 dev/build_v449.py sub_v405.py sub_v405lt.py > /dev/null && mv sub_v405lt.py sub_v405.py
fi
if [ "${MPF:-0}" = "1" ]; then   # v443: FASTR routing in moeprep (identical keys / order)
  python3 dev/build_v443.py sub_v405.py sub_v405mp.py > /dev/null && mv sub_v405mp.py sub_v405.py
fi
python3 dev/build_trim.py sub_v405.py sub_v405t.py > /dev/null
python3 dev/unif.py sub_v405t.py sub_v405u0.py > /dev/null
python3 dev/build_pxpar.py sub_v405u0.py sub_v405u.py > /dev/null
if [ "${PQ0:-0}" = "1" ]; then   # v411: q_len-8 attention with one FP8 query plane at B >= _A_PQ0_MINB
  python3 dev/build_v411.py sub_v405u.py sub_v405p.py > /dev/null && mv sub_v405p.py sub_v405u.py
fi
K="_XMOE_MINT=${XMINT:-17},_BND6=0,_WCMS=0,_LT_SEARCH=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=${MG:-0},_A_HSORT=${HS:-1},_PSS16=${PSS16:-2},_OGRID_FULL=${OGF:-0},_S1R=${S1R:-1}"
[ "${NOSC6:-0}" = "1" ] || K="$K,_SC6=${SC6:-1}"
[ "${YS:-0}" = "1" ] && K="$K,_G3WS=${G3WS:-1}"
[ "${FP:-0}" = "1" ] && K="$K,_XFINPP=${XFINPP:-1}"
[ "${MPL:-0}" = "1" ] && K="$K,_MPL2=${MPL2:-1}"
[ "${PQ0:-0}" = "1" ] && K="$K,_A_PQ0_MINB=${PQ0MINB:-16}"
[ "${M8S:-0}" = "1" ] && K="$K,_M8DRYR=${DRYR:-0},_M8CXB=${CXB:-1}"
[ "${M8D:-0}" = "1" ] && K="$K,_M8CDRY=${CDRY:-2}"
[ "${M8R:-0}" = "1" ] && K="$K,_M8FASTR=${FASTR:-1}"
[ "${PSR:-0}" = "1" ] && K="$K,_PSR=${PSRK:-1},_PSR_ECAP=${PECAP:-0}"
[ "${PIPE:-0}" = "1" ] && K="$K,_A_PIPE=${APIPE:-1}"
[ "${GC:-0}" = "1" ] && K="$K,_XGATHC=${XGATHC:-1}"
[ "${EF:-0}" = "1" ] && K="$K,_XEFIN=${XEFIN:-1}"
[ "${XF:-0}" = "1" ] && K="$K,_XFIRST_C=${XFC:-1},_XFIRST_W=${XFW:-1}"
[ "${UW:-0}" = "1" ] && K="$K,_UNP_RDMAX=${UNPRD:-16}"
[ "${RT:-0}" = "1" ] && K="$K,_XRTC_ON=${XRTC:-1}"
[ "${GP:-0}" = "1" ] && K="$K,_XGRP=${XGRP:-1},_XGRP_PCT=${XGRPPCT:-100}"
[ "${LK:-0}" = "1" ] && K="$K,_XLOCK=${XLOCK:-1}"
[ "${EP:-0}" = "1" ] && K="$K,_XEREL=${XEREL:-0},_XPFL2=${XPFL2:-0}"
[ "${SW:-0}" = "1" ] && K="$K,_MOEWAD=${MOEWAD:-0}"
[ "${GR:-0}" = "1" ] && K="$K,_XGRID=${XGRID:-0}"
[ "${XR:-0}" = "1" ] && K="$K,_XXREL=${XXREL:-1}"
[ "${MPF:-0}" = "1" ] && K="$K,_MPFR=${MPFR:-1}"
[ "${CD:-0}" = "1" ] && K="$K,_CDR=${CDR:-1},_CDR_MINT=${CDRT:-1}"
[ "${UN:-0}" = "1" ] && K="$K,_UNPACE=${UNP:-2}"
[ "${LT:-0}" = "1" ] && K="$K,_A_LTRIG_SW=${LTSW:-1}"
[ "${MP:-0}" = "1" ] && K="$K,_MP256=${MPT:-9}"
[ "${EPK:-0}" = "1" ] && K="$K,_XEPIPK=${XEP:-1}"
[ "${ZF:-0}" = "1" ] && K="$K,_UZK=${UZK:-4},_UFL=${UFL:-0},_BND4_ETT=${ETT:-16},_PC8T=${PC8T:-16},_OGT=${OGT:-8},_OGRID16=${OGRID16:-116}"
python3 dev/finalize.py sub_v405u.py $OUT "$K" | tail -1
sed -i "s/^_M8XB = int(os.environ.get(\"MUSE_M8XB\", \"1\"))/_M8XB = int(os.environ.get(\"MUSE_M8XB\", \"${XB:-1}\"))/; s/^_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))/_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"${FR:-1}\"))/" $OUT
grep -q "MUSE_M8XB\", \"${XB:-1}\"" $OUT && grep -q "MUSE_M8FR\", \"${FR:-1}\"" $OUT
if [ "${G3:-0}" = "1" ]; then
  sed -i 's/^G3_BATCHES = (1, 16)$/G3_BATCHES = (1, 16, 32)/' $OUT
  grep -q "^G3_BATCHES = (1, 16, 32)$" $OUT
fi
python3 - "$OUT" <<'PY'
import sys
f = sys.argv[1]; s = open(f).read(); n = len(s.encode())
compile(s, f, "exec"); assert n < 1_000_000 and "keell0renz" not in s
print(f, n, "bytes")
PY
