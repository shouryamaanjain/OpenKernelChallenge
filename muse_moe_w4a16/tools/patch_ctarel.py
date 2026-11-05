"""Patch a hybrid submission's external WGS kernel (after tools/patch_nofence.py) with OKC_CTAREL (off unless
-DOKC_CTAREL=1 or the third argument): unit-end counts are published once per CTA instead of once per warpgroup.

The four consumer warpgroups always run the same segment (same unit, same stages), so they reach every deferred flush
together. With CTAREL a 512-thread named barrier (11) joins them and thread 0 alone publishes the unit end with
weight 4: kind 1 (a phase-A whole unit: doneAs += 4, the x producer still waits for 8 per phase-B stage) and kind 2 /
the last-arriver atomic (a split share: one shared counter per fixup slot, += 4 nst, complete at 64). The finisher
of each warpgroup polls the shared counter for 4 (16 - nst). Each release is cumulative over the stores of all four
warpgroups, ordered before it by the barrier. Why: a GPU-scope release costs the whole SM about 0.13 us and holds its
warpgroup about 0.9 us under the weight stream (fence count is the cost); this cuts the unit-end releases 4x.
usage: python tools/patch_ctarel.py in.py out.py [default]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_NOFENCE\n",
    "#ifndef OKC_CTAREL\n#define OKC_CTAREL %d  // WGS: unit-end counts once per CTA, bit 0 whole phase-A units, bit 1 split shares (tools/patch_ctarel.py)\n#endif\n"
    "#ifndef OKC_NOFENCE\n" % dflt)
# kind 1: one release per CTA (weight 4)
rep("""    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;""",
    """#if OKC_CTAREL & 1
    asm volatile("bar.sync 11, %0;\\n" ::"n"(NT) : "memory");  // all four warpgroups' epilogue stores are done
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(4) : "memory");
#else
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
    pd.kind = 0;
    return;
  }
  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + ((OKC_CTAREL & 2) ? 0 : wg);  // (CTAREL bit 1: one counter per slot, weight 4)
  constexpr int CW = (OKC_CTAREL & 2) ? 4 : 1;""")
# kind 2 (designated-finisher path): one release per CTA
rep("""  if (pd.kind == 2) {
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(pd.nst) : "memory");
    pd.kind = 0;
    return;
  }
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }""",
    """  if (pd.kind == 2) {
#if OKC_CTAREL & 2
    asm volatile("bar.sync 11, %0;\\n" ::"n"(NT) : "memory");  // all four warpgroups' partial red.adds are issued
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(CW * pd.nst) : "memory");
#else
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(fc), "r"(pd.nst) : "memory");
#endif
    pd.kind = 0;
    return;
  }
#if OKC_CTAREL & 2
  // one poller for the CTA (the shared counter must not be reset while another warpgroup still polls it)
  if (threadIdx.x == 0) { while (ld_acquire(fc) < CW * (16 - pd.nst)) __nanosleep(32); }
  asm volatile("bar.sync 11, %0;\\n" ::"n"(NT) : "memory");
#else
  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }
#endif""")
# last-arriver path: one atomic per CTA, the verdict broadcast to the four warpgroups
rep("""  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
  const bool last = S.wglast[wg];""",
    """#if OKC_CTAREL & 2
  asm volatile("bar.sync 11, %0;\\n" ::"n"(NT) : "memory");  // all four warpgroups' partial red.adds are issued
  if (threadIdx.x == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(CW * pd.nst) : "memory");
    const int lst = old + CW * pd.nst == CW * 16;
    S.wglast[0] = lst; S.wglast[1] = lst; S.wglast[2] = lst; S.wglast[3] = lst;
  }
  asm volatile("bar.sync 11, %0;\\n" ::"n"(NT) : "memory");
#else
  if (wt == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(old) : "l"(fc), "r"(pd.nst) : "memory");
    S.wglast[wg] = old + pd.nst == 16;
  }
  asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
#endif
  const bool last = S.wglast[wg];""")
# the finisher's phase-A release after its epilogue: one per CTA
rep("""    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
  }
}""", """#if OKC_CTAREL & 2
    asm volatile("bar.sync 11, %0;\\n" ::"n"(NT) : "memory");
    if (threadIdx.x == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(4) : "memory");
#else
    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
#endif
  }
}""")
rep("""  if (wt == 0) *fc = 0;
  if (!PB) {""", """  if ((OKC_CTAREL & 2) ? threadIdx.x == 0 : wt == 0) *fc = 0;  // (CTAREL bit 1: the shared counter, nobody polls it any more)
  if (!PB) {""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_CTAREL =", dflt)
