"""Patch a PBP-patched hybrid (tools/patch_pbp.py output; PBP itself may stay off) with OKC_PBAW: a dynamic phase-A
tail of WHOLE units (off unless -DOKC_PBAW=1). Grid-80 stamps with full per-segment buffers: the W path's phase-B end
is inherited from the phase-A end (corr 0.89-0.96, phase-B durations nearly uniform), and phase A ends with a 28 us
min -> max spread (corr(end, stage sum) 0.98: the static cost tables cannot predict per-CTA stage time). With PBAW the
static phase-A ranges stop at the unit boundary at (1 - OKC_PBAWF/256) of phase A's cost; the remaining whole units
are claimed at run time through PBP's shared queue (weight producer: atomicAdd(ctr[0]) when its first stage's slot is
free, posts the unit or -1; x producer and consumers follow the queue). A pooled unit is an ordinary whole unit (its
epilogue writes xB and defers its doneAs release as usual): no fixup slots, no new epilogue. Not with PBP on (one queue
per launch in this version).
usage: python tools/patch_pbaw.py in_pbp.py out.py [default] [pbawf]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
pbawf = int(sys.argv[4]) if len(sys.argv) > 4 else 51
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


assert "OKC_PBPQ" in src, "apply tools/patch_pbp.py first"
rep("#ifndef OKC_PBP\n", "#ifndef OKC_PBAW\n#define OKC_PBAW %d  // dynamic phase-A tail of whole units (tools/patch_pbaw.py)\n#endif\n"
    "#ifndef OKC_PBAWF\n#define OKC_PBAWF %d  // PBAW: pooled share of phase A's cost, /256\n#endif\n#ifndef OKC_PBP\n" % (dflt, pbawf))
rep("  int pus, pnch;      // PBP: first pooled phase-B unit, pooled chunks (4 per unit)",
    "  int pus, pnch;      // PBP: first pooled phase-B unit, pooled chunks (4 per unit)\n"
    "  int pusA, pnchA;    // PBAW: first pooled phase-A unit, pooled (whole) units")
# ---- ranges: phase A's static part ends at its pool's first unit
rep("  g1 = c == G - 1 ? ((OKC_PBP && pb) ? S.pus * 16 : (nj << (9 - pb))) :",
    "  g1 = c == G - 1 ? ((OKC_PBP && pb) ? S.pus * 16 : (OKC_PBAW && !pb) ? S.pusA * 16 : (nj << (9 - pb))) :")
rep("  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);", """#if OKC_PBAW
  static_assert(!OKC_PBP, "PBAW: one queue per launch (PBP off)");
  if (nj == 0) { S.pusA = 0; S.pnchA = 0; }
  else {  // the pool: whole phase-A units from the one holding cost position (1 - PBAWF/256) of the total to the end
    const uint32_t tot = S.wtot;
    const uint32_t xs = tot - (uint32_t)(((unsigned long long)tot * OKC_PBAWF) >> 8);
    int j = 0;
    while (j + 1 < nj && (uint32_t)S.wcp[j + 1] <= xs) ++j;
    const uint32_t cu = (uint32_t)wgs_cost(0, S.jC[j]) * 16u;  // one unit's cost (16 stages)
    int ub = (int)((xs - (uint32_t)S.wcp[j] + cu - 1) / cu);
    if (ub > 32) ub = 32;
    const int us = j * 32 + ub, js = us >> 5, ubs = us & 31;
    S.pusA = us;
    S.pnchA = nj * 32 - us;
    S.wtot = (uint32_t)S.wcp[js] + (uint32_t)ubs * (uint32_t)wgs_cost(0, S.jC[js]) * 16u;  // the static part's total
  }
#endif
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);""")
# ---- weight producer: pooled phase-A units after its static phase-A stages
rep("""        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      }
    }
  };""", """        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      }
#if OKC_PBAW
      if (pb == 0) {  // pooled phase-A units: claim one when its first weight slot is free, post it, stream it
        const int nch = S.pnchA, us = S.pusA;
        for (int m = 0;; ++m) {
          if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 6000 + m);
          int k = nch > 0 ? atomicAdd(p.ctr + 0, 1) : nch;
          if (k >= nch) k = -1;
          S.pq[m & 15] = k;
          asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(m + 1) : "memory");
          if (k < 0) break;
          const int u = us + k, j = u >> 5, ub = u & 31;
          for (int st = 0; st < 16; ++st, ++n) {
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
# ---- x producer: the pooled phase-A units' x tiles, in the posting order
rep("""      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
#if OKC_PBP
  {  // pooled phase-B chunks, in the weight producer's posting order""", """      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
#if OKC_PBAW
    if (pb == 0) {  // pooled phase-A units, in the weight producer's posting order
      const int us = S.pusA;
      int cj = -1, np = 8;
      const __nv_bfloat16* xb = p.xA;
      for (int m = 0;; ++m) {
        for (;;) {
          int q;
          asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
          if (q > m) break;
          __nanosleep(32);
        }
        const int k = S.pq[m & 15];
        if (k < 0) break;
        const int u = us + k, j = u >> 5;
        for (int st = 0; st < 16; ++st, ++n) {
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
# ---- consumers: phase A's loop continues with the posted whole units
rep("""#if OKC_PBP
      else if (PB) {  // PBP: the next pooled chunk the weight producer claimed for this CTA (-1: none left)""",
    """#if OKC_PBP || OKC_PBAW
      else if (PB ? OKC_PBP : OKC_PBAW) {  // PBP / PBAW: the next pooled chunk / unit claimed for this CTA (-1: none left)""")
rep("""        gs = (S.pus + k / OKC_PBPQ) * 16 + (k % OKC_PBPQ) * (16 / OKC_PBPQ);
        ge = gs + 16 / OKC_PBPQ;""", """        if (PB) {
          gs = (S.pus + k / OKC_PBPQ) * 16 + (k % OKC_PBPQ) * (16 / OKC_PBPQ);
          ge = gs + 16 / OKC_PBPQ;
        } else {  // PBAW: a whole phase-A unit
          gs = (S.pusA + k) * 16;
          ge = gs + 16;
        }""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_PBAW =", dflt, "PBAWF =", pbawf)
