"""Patch a PBP-patched hybrid (tools/patch_pbp.py output) with OKC_PBA (dynamic phase-A tail; off unless -DOKC_PBA=1).
H200 useg (xlab20): phase A ends with a 18-27 us min -> max spread (corr(end, stage sum) 0.96-0.98: the cost tables
cannot predict per-CTA stage time), and phase B's static ranges inherit it as dependency waits and late starts.
With PBA the static phase-A ranges stop at the unit boundary at (1 - OKC_PBAF/256) of phase A's cost; the remaining
whole units are 4-stage chunks claimed at run time through PBP's shared queue (the weight producer claims with
atomicAdd(ctr[0]) after its static phase-A stages and posts -1 when the pool is empty; the x producer and the
consumers follow the queue; one running queue index per reader across both phases). A pooled phase-A chunk is a
stream-K share of its unit with its own fixup slot (grid + 1 + pooled unit index): the existing split path (red.add
partials, deferred atom.acq_rel count, last arriver finishes: SwiGLU epilogue + doneAs release) does the rest.
WGS_SLOTS 160 -> 320 (CUDA and the Python scratch size) so the pooled units have slots; the pool is clamped to them.
usage: python tools/patch_pba.py in_pbp.py out.py [default] [pbaf]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
pbaf = int(sys.argv[4]) if len(sys.argv) > 4 else 26
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


assert "OKC_PBP" in src, "apply tools/patch_pbp.py first"
rep("#ifndef OKC_PBP\n", "#ifndef OKC_PBA\n#define OKC_PBA %d  // dynamic phase-A tail (tools/patch_pba.py)\n#endif\n"
    "#ifndef OKC_PBAF\n#define OKC_PBAF %d  // PBA: pooled share of phase A's cost, /256\n#endif\n#ifndef OKC_PBP\n" % (dflt, pbaf))
rep("constexpr int WGS_SLOTS = 160;", "constexpr int WGS_SLOTS = 320;")
rep("  int pus, pnch;      // PBP: first pooled phase-B unit, pooled chunks (4 per unit)",
    "  int pus, pnch;      // PBP: first pooled phase-B unit, pooled chunks (4 per unit)\n"
    "  int pusA, pnchA;    // PBA: first pooled phase-A unit, pooled chunks (4 per unit)")
# ---- ranges: phase A's static part ends at its pool's first unit (clamped so every pooled unit has a fixup slot)
rep("  g1 = c == G - 1 ? ((OKC_PBP && pb) ? S.pus * 16 : (nj << (9 - pb))) :",
    "  g1 = c == G - 1 ? ((OKC_PBP && pb) ? S.pus * 16 : (OKC_PBA && !pb) ? S.pusA * 16 : (nj << (9 - pb))) :")
rep("  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);", """#if OKC_PBA
  if (nj == 0) { S.pusA = 0; S.pnchA = 0; }
  else {  // the pool: whole phase-A units from the one holding cost position (1 - PBAF/256) of the total to the end
    const uint32_t tot = S.wtot;
    const uint32_t xs = tot - (uint32_t)(((unsigned long long)tot * OKC_PBAF) >> 8);
    int j = 0;
    while (j + 1 < nj && (uint32_t)S.wcp[j + 1] <= xs) ++j;
    const uint32_t cu = (uint32_t)wgs_cost(0, S.jC[j]) * 16u;  // one unit's cost (16 stages)
    int ub = (int)((xs - (uint32_t)S.wcp[j] + cu - 1) / cu);
    if (ub > 32) ub = 32;
    int us = j * 32 + ub;
    const int umax = WGS_SLOTS - (int)gridDim.x - 2;  // pooled unit q uses fixup slot grid + 1 + q
    if (nj * 32 - us > umax) us = nj * 32 - umax;
    const int js = us >> 5, ubs = us & 31;
    S.pusA = us;
    S.pnchA = (nj * 32 - us) * 4;
    S.wtot = (uint32_t)S.wcp[js] + (uint32_t)ubs * (uint32_t)wgs_cost(0, S.jC[js]) * 16u;  // the static part's total
  }
#endif
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);""")
# ---- weight producer: one queue index across both pools; phase-A pool after its static phase-A stages
rep("  int ws = 0, n = 0;\n  uint32_t wph = 0;\n  int pb = 0, i = 0, gs = -1;",
    "  int ws = 0, n = 0;\n  uint32_t wph = 0;\n  int pb = 0, i = 0, gs = -1;\n  int pm = 0;  // PBA / PBP: queue entries posted")
rep("""        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      }
    }
  };""", """        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      }
#if OKC_PBA
      if (pb == 0) {  // pooled phase-A chunks: claim one when its first weight slot is free, post it, stream it
        const int nch = S.pnchA, us = S.pusA;
        for (;; ++pm) {
          if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 6000 + pm);
          int k = nch > 0 ? atomicAdd(p.ctr + 0, 1) : nch;
          if (k >= nch) k = -1;
          S.pq[pm & 15] = k;
          asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(pm + 1) : "memory");
          if (k < 0) { ++pm; break; }
          const int u = us + (k >> 2), j = u >> 5, ub = u & 31;
          for (int st = (k & 3) * 4; st < (k & 3) * 4 + 4; ++st, ++n) {
            if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 6100 + st);
            uint64_t* bar = S.bars + BW_F + ws;
            const unsigned char* src = p.wAs + ((size_t)(((S.jE[j] << 5) + ub) * 16 + st)) * (size_t)WGS_GB;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(WGS_GB) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                         ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GB), "r"(smem_u32(bar)) L2H_ARG : "memory");
            if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
          }
        }
      }
#endif
    }
  };""")
wp_old = """    for (int m = 0;; ++m) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 7000 + m);
      int k = nch > 0 ? atomicAdd(p.ctr + 1, 1) : nch;
      if (k >= nch) k = -1;
      S.pq[m & 15] = k;
      asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(m + 1) : "memory");"""
rep(wp_old, """    for (;; ++pm) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 7000 + pm);
      int k = nch > 0 ? atomicAdd(p.ctr + 1, 1) : nch;
      if (k >= nch) k = -1;
      S.pq[pm & 15] = k;
      asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(pm + 1) : "memory");""")
# ---- x producer: the same queue index; phase-A pool after its static phase-A stages
rep("  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;",
    "  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  int pm = 0;  // PBA / PBP: queue entries read")
rep("""      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
#if OKC_PBP
  {  // pooled phase-B chunks, in the weight producer's posting order""", """      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
#if OKC_PBA
    if (pb == 0) {  // pooled phase-A chunks, in the weight producer's posting order
      const int us = S.pusA;
      int cj = -1, np = 8;
      const __nv_bfloat16* xb = p.xA;
      for (;; ++pm) {
        for (;;) {
          int q;
          asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
          if (q > pm) break;
          __nanosleep(32);
        }
        const int k = S.pq[pm & 15];
        if (k < 0) { ++pm; break; }
        const int u = us + (k >> 2), j = u >> 5;
        for (int st = (k & 3) * 4; st < (k & 3) * 4 + 4; ++st, ++n) {
          if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 9000 + st);
          if (j != cj) {
            cj = j;
            np = ((S.jC[j] + 7) >> 3) << 3;
            xb = p.xA + (size_t)S.jrow[j] * HD;
            while (ld_acquire(p.xready + j) < np) __nanosleep(32);  // every row gathered
          }
          uint64_t* bar = S.bars + BX_F + xs;
          const uint32_t bytes = (uint32_t)np * 512u;
          asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                       ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(xb + (size_t)st * np * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
          if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
        }
      }
    }
#endif
  }
#if OKC_PBP
  {  // pooled phase-B chunks, in the weight producer's posting order""")
xp_old = """    for (int m = 0;; ++m) {
      for (;;) {
        int q;
        asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
        if (q > m) break;
        __nanosleep(32);
      }
      const int k = S.pq[m & 15];"""
rep(xp_old, """    for (;; ++pm) {
      for (;;) {
        int q;
        asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
        if (q > pm) break;
        __nanosleep(32);
      }
      const int k = S.pq[pm & 15];""")
# ---- consumers: one queue index (by reference) across both phases
rep("__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {",
    "__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq, int& pm) {")
rep("  for (int gs = wgs_split(PB, g0, g1), ge = g1, pm = 0;;) {", "  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {")
rep("#if OKC_PBP\n      else if (PB) {  // PBP: the next pooled chunk", "#if OKC_PBP || OKC_PBA\n      else if (PB ? OKC_PBP : OKC_PBA) {  // PBP / PBA: the next pooled chunk")
rep("        gs = (S.pus + (k >> 2)) * 16 + (k & 3) * 4;", "        gs = ((PB ? S.pus : S.pusA) + (k >> 2)) * 16 + (k & 3) * 4;")
rep("    const int slot = (OKC_PBP && PB && u >= S.pus) ? -2\n",
    "    const int slot = (OKC_PBP && PB && u >= S.pus) ? -2\n"
    "                   : (OKC_PBA && !PB && u >= S.pusA) ? (int)gridDim.x + 1 + (u - S.pusA)\n")
rep("    int seq = 0;\n", "    int seq = 0;\n    int pm = 0;  // PBA / PBP: queue entries consumed\n")
rep("wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);", "wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq, pm);")
rep("wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);", "wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq, pm);")
out = full[:_a] + src + full[_b:]
# Python scratch size: the fixup area grows with WGS_SLOTS
assert out.count("_X_WGS_SLOTS = 160") == 1
out = out.replace("_X_WGS_SLOTS = 160", "_X_WGS_SLOTS = 320")
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_PBA =", dflt, "PBAF =", pbaf)
