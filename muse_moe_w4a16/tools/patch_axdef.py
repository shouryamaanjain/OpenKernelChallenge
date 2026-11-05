"""AXDEF: the external WGS kernel's phase-A split shares issue their count atomic at the END of the share (right after
their partial sums' red.adds and a warpgroup barrier) instead of inside the deferred flush at the next segment's
commit group OKC_WGSFCI. The atomic's result (whether this share completed the unit) is only read at that deferred
point, so its GPU-scope round trip (queued behind the SM's in-flight weight bytes, ~2 us on the H200: the 'kind 2'
flush) overlaps the next segment's first stage instead of stalling the warpgroup there. Same ordering as before:
barrier (every thread's red.adds) -> thread 0's atom.acq_rel; the finisher's read-back follows thread 0's acquire and
the deferred flush's warpgroup barrier. Phase B (designated finisher, fire-and-forget counts) is unchanged.
-DOKC_AXDEF=1 (default 0: as before). Hybrid file, _X_CUDA_SRC only.
usage: python tools/patch_axdef.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_AXDEF\n#define OKC_AXDEF 0  // tools/patch_axdef.py: phase-A split counts issued at the share's end\n#endif")
rep("struct WgsPend { int kind, u, slot, nst; };",
    "struct WgsPend { int kind, u, slot, nst; int aold; };  // (aold: AXDEF kind 4, thread 0's early count result)")
# the deferred flush: kind 4 = the count was issued at the share's end, its result is in pd.aold (thread 0)
rep("""  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {""", """  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
#if OKC_AXDEF
  if (pd.kind == 4) {
    if (wt == 0) S.wglast[wg] = pd.aold + pd.nst == 16;  // (the atomic was issued at the share's end)
    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    pd.kind = 0;
    if (!S.wglast[wg]) return;
  } else
#endif
  if constexpr (DF) {""")
# the share's end: phase A, non-designated -> barrier + early atomic (kind 4)
rep("""    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};""",
    """    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
#if OKC_AXDEF == 1
    if (!PB && pd.kind == 2 && !((OKC_WGSDFIN >> 0) & 1)) {
      // AXDEF: every thread's red.adds above, then thread 0's count (acq_rel, as the deferred flush did); the result
      // is read at the next segment's commit group OKC_WGSFCI (wgs_flush kind 4)
      asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
      int aold = 0;
      if (wt == 0)
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n"
                     : "=r"(aold) : "l"(wgs_cnt(p, PB) + slot * 4 + wg), "r"(s1 - s0) : "memory");
      pd.kind = 4;
      pd.aold = aold;
    }
#endif""")
# ---- AXDEF=2: the count is issued at the deferred point (commit group OKC_WGSFCI, red.adds drained as before) and
# its result read at the first stage's last commit group (the round trip overlaps groups FCI+1 .. 7)
rep("""        if (FIRST && ci == OKC_WGSFCI && pd.kind) {
          if (OKC_USEG && wt == 0) { USEG(segi, 5, gtimer()); USEG(segi, 6, (unsigned long long)u | ((unsigned long long)pd.kind << 20)); }
          wgs_flush<PB>(p, S, pd);
          if (OKC_USEG && wt == 0) USEG(segi, 7, gtimer());
        }""", """        if (FIRST && ci == OKC_WGSFCI && pd.kind) {
          if (OKC_USEG && wt == 0) { USEG(segi, 5, gtimer()); USEG(segi, 6, (unsigned long long)u | ((unsigned long long)pd.kind << 20)); }
#if OKC_AXDEF == 2
          if (!PB && pd.kind == 2 && !((OKC_WGSDFIN >> 0) & 1)) {
            // AXDEF=2: barrier (every thread's red.adds, long issued) -> thread 0's count; result read at group 7
            asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
            int aold = 0;
            if (wt == 0)
              asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n"
                           : "=r"(aold) : "l"(wgs_cnt(p, PB) + pd.slot * 4 + wg), "r"(pd.nst) : "memory");
            pd.kind = 4;
            pd.aold = aold;
          } else
#endif
          wgs_flush<PB>(p, S, pd);
          if (OKC_USEG && wt == 0) USEG(segi, 7, gtimer());
        }
#if OKC_AXDEF == 2
        if (FIRST && ci == 7 && pd.kind == 4) wgs_flush<PB>(p, S, pd);  // AXDEF=2: the count's result, then (last) the unit
#endif""")

out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
