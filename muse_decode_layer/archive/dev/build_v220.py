"""v220 = v219 + WMIX in the T >= 16 (moe session) MoE kernel: per-CTA item order chosen at run time (rr bits 24-27).

Every CTA runs its A units (36 KB, DRAM-bound) first and its W units (wgmma N 32-64, compute-bound at ~18-22 GB/s per
SM) last, so the whole grid is DRAM-saturated during the A stretch and leaves DRAM idle during the W stretch of each
phase (H200 layer-routing traces: v32 W13 W units start at ~71 us on every CTA, phase 0 ends ~133 us). WMIX mixes the
two kinds across SMs:
  bit 0: phase 0, CTAs b < G/2 that hold W units take them first (the snake puts the hottest experts' W13 units there)
  bit 1: phase 1, CTAs whose W2 W units belong only to experts whose W13 units all sit on phase-0 W-first CTAs (done
         early) take them first
Knobs: _MOEWMIX (T > 32), _MOEWMIXS (8 < T <= 32). Default 0 = v219 behaviour.
usage: python build_v220.py sub_v219.py sub_v220.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
i = s.index('MOE_SRC = r"""')
j = s.index('"""', i + 15)
m = s[i:j]


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:60], src.count(old))
    return src.replace(old, new)


# Params / Sched fields
m = rep(m, "  int wadapt;", "  int wadapt;\n  int wmix;                  // layer: WMIX mode (rr bits 24-27)")
m = rep(m, "  int nwb[2], a0[2], a1[2];", "  int nwb[2], a0[2], a1[2];\n  int wf[2];                 // WMIX: this CTA takes its W units first in phase ph")
m = rep(m, "  p.dq1pc = (int)((rr >> 20) & 15);", "  p.dq1pc = (int)((rr >> 20) & 15);\n  p.wmix = (int)((rr >> 24) & 15);")

# build_order: the per-phase W-first flag of this CTA (lane ph), after its W row count
m = rep(m, "    S.nwb[ph] = nwb;", r"""    S.nwb[ph] = nwb;
    {
      // WMIX: phase 0, the first half of the grid (the snake's first row holds the hottest experts' W13 units there)
      // runs its W units first, so W (compute-bound) and A (DRAM-bound) units overlap across SMs. Phase 1: W-first
      // only when every W2 unit of this CTA belongs to an expert whose W13 units all ran W-first (complete early).
      int wf = 0;
      if (ph == 0) {
        wf = (p.wmix & 1) && nwb > 0 && b < G / 2;
      } else if ((p.wmix & 2) && nwb > 0) {
        wf = 1;
#pragma unroll 1
        for (int kw = 0; kw < nwb && wf; kw++) {
          const int i = kw * G + (SNAKE_FLIP(kw, 1) ? G - 1 - b : b);
          const int o = wfind(S.wb[1], S.nwe, i);
#pragma unroll 1
          for (int i0 = S.wb[0][o]; i0 < S.wb[0][o + 1]; i0++) {
            const int r0 = i0 / G, c0 = SNAKE_FLIP(r0, 0) ? G - 1 - (i0 - r0 * G) : i0 - r0 * G;
            if (c0 >= G / 2) { wf = 0; break; }
          }
        }
      }
      S.wf[ph] = wf;
    }""")

# get_item: run-time order (moe v134 / v134c sources: v134c compiles the W branch out under DBG_NOW)
G134 = """#ifdef WFIRST
  // W units first: they are long (~23 A units each) and phase 1's W units wait for their expert's W13 units, so
  // starting them early keeps the CTAs that hold them from finishing last
  const int nwk = S.nwb[ph];
  const bool isw = k < nwk;
  if (!isw) k -= nwk;
  if (isw) {
    const int kw = k;
#else
  if (k >= na) {
    const int kw = k - na;
#endif"""
G134C = """#ifdef WFIRST
  // W units first: they are long (~23 A units each) and phase 1's W units wait for their expert's W13 units, so
  // starting them early keeps the CTAs that hold them from finishing last
#ifdef DBG_NOW
  constexpr int nwk = 0;  // A-only build: no W items (the W branch below compiles out)
  constexpr bool isw = false;
#else
  const int nwk = S.nwb[ph];
  const bool isw = k < nwk;
#endif
  if (!isw) k -= nwk;
  if (isw) {
    const int kw = k;
#else
#ifdef DBG_NOW
  if (false) {  // A-only build: no W items (this branch compiles out)
#else
  if (k >= na) {
#endif
    const int kw = k - na;
#endif"""
WMIXG = """  // WMIX: S.wf[ph] = this CTA's W units first in phase ph (else A units first)
  const bool wfst = S.wf[ph];
  const int nwk = S.nwb[ph];
  const bool isw = wfst ? k < nwk : k >= na;
  const int kw = wfst ? k : k - na;
  if (wfst && !isw) k -= nwk;
  if (isw) {"""
if m.count(G134) == 1:
    m = m.replace(G134, WMIXG)
else:
    assert m.count(G134C) == 1
    m = m.replace(G134C, "#ifdef DBG_NOW\n  if (false) {  // A-only build: no W items (this branch compiles out)\n    const int kw = 0;\n#else\n" + WMIXG + "\n#endif")

# thread 0's early first A unit: only when phase 0's first item is an A unit
m = rep(m, """#else
      if (S.a1[0] > S.a0[0]) {
#endif
        Desc d;
        get_item(S, 0, 0, d);""", """#else
      if (S.a1[0] > S.a0[0] && !S.wf[0]) {
#endif
        Desc d;
        get_item(S, 0, 0, d);""")
s = s[:i] + m + s[j:]

# knobs and call sites (rr bits 24-27)
old = "_MOEDQ1PC = 1   # its units per CTA (rr bits 20-23)\n"
s = rep(s, old, old + "_MOEWMIX = 0   # WMIX mode of the T > 32 moe calls (rr bits 24-27): 1 phase 0 mixed, 2 phase-1 early W2 first, 3 both\n"
        "_MOEWMIXS = 0  # the same for 8 < T <= 32\n")
old = "_MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20)"
new = "_MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if T > 32 else _MOEWMIXS) << 24)"
assert s.count(old) == 3, s.count(old)
s = s.replace(old, new)
s = re.sub(r'"muse_layer_v219', '"muse_layer_v220', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
