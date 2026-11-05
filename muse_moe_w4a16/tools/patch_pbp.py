"""Patch a hybrid submission's external WGS kernel (_X_CUDA_SRC) with OKC_PBP (dynamic phase-B tail; off unless
-DOKC_PBP=1). H200 useg (xlab20): phase B ends with a median -> max spread of 9-13 us at bs 192-384 (min -> max
14-25 us, driven by the phase-A end spread and dependency waits, not by phase-B stage sums), and the grid barrier waits
for the slowest CTA. With PBP the static stream-K ranges cover phase B's cost only up to the unit boundary at
(1 - OKC_PBPF/256) of the total; the remaining whole units (the end of the job order) are split into 4-stage chunks
claimed at run time:
  - the weight producer (lane 0), once its static stages are issued, claims chunk k = atomicAdd(ctr[1]) when it needs
    the next weight slot and posts k (or -1: pool empty) to a 16-entry shared queue (release.cta);
  - the x producer and the consumers follow the queue in order (acquire.cta polls), the consumers through the same
    wgs_phase<true> loop (no extra stage-loop copies);
  - a pooled chunk adds its partial sums, already scaled like the epilogue (gsB x (1 + normw) per row), straight into
    ybuf with red.add (no fixup slot, no finisher). ybuf therefore has to be zero at launch start: the final pass
    clears every row it has read (each route row is read by exactly one CTA), and prepare() allocated it zeroed.
usage: python tools/patch_pbp.py in.py out.py [default] [pbpf]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
pbpf = int(sys.argv[4]) if len(sys.argv) > 4 else 51
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_FWARM\n", "#ifndef OKC_PBP\n#define OKC_PBP %d  // dynamic phase-B tail (tools/patch_pbp.py)\n#endif\n"
    "#ifndef OKC_PBPF\n#define OKC_PBPF %d  // PBP: pooled share of phase B's cost, /256\n#endif\n"
    "#ifndef OKC_PBPQ\n#define OKC_PBPQ 4  // PBP: chunks per pooled unit (1, 2 or 4: 16, 8 or 4 stages each)\n#endif\n"
    "#ifndef OKC_PBPZF\n#define OKC_PBPZF 0  // PBP: 1 = the final clears the ybuf rows it read (v1) instead of start-up zeroing\n#endif\n"
    "#ifndef OKC_PBPZB\n#define OKC_PBPZB 0  // PBPZF: 1 = clear the rows with TMA bulk stores of a zeroed smem block\n#endif\n"
    "#ifndef OKC_PBPDF\n#define OKC_PBPDF 0  // PBP: 1 = a pending finisher flush waits past pooled chunks to the end of phase B (loses: end delays are not absorbed)\n#endif\n#ifndef OKC_FWARM\n" % (dflt, pbpf))
rep("""  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost""", """  uint32_t wtot;      // WGS: phase-A total cost
  uint32_t wtotB;     // WGS: phase-B total cost (PBP: of the static part)
  int pus, pnch;      // PBP: first pooled phase-B unit, pooled chunks (4 per unit)
  int pqn;            // PBP: chunks posted by the weight producer (release.cta)
  int pq[16];         // PBP: posted chunk ids (-1: pool empty)""")
rep("    S.preissuedB = 0;\n", "    S.preissuedB = 0;\n    S.pqn = 0;\n")
# ---- ranges: phase B's static part ends at the pool's first unit
rep("  g1 = c == G - 1 ? (nj << (9 - pb)) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);",
    "  g1 = c == G - 1 ? ((OKC_PBP && pb) ? S.pus * 16 : (nj << (9 - pb))) : wgs_stage_at(S, nj, pb, tot * (uint32_t)(c + 1) / (uint32_t)G);")
rep("  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);", """#if OKC_PBP
  if (nj == 0) { S.pus = 0; S.pnch = 0; }
  else {  // the pool: whole phase-B units from the one holding cost position (1 - PBPF/256) of the total to the end
    const uint32_t tot = S.wtotB;
    const uint32_t xs = tot - (uint32_t)(((unsigned long long)tot * OKC_PBPF) >> 8);
    int j = 0;
    while (j + 1 < nj && (uint32_t)S.wcpB[j + 1] <= xs) ++j;
    const uint32_t cu = (uint32_t)wgs_cost(1, S.jC[j]) * 16u;  // one unit's cost (16 stages)
    int ub = (int)((xs - (uint32_t)S.wcpB[j] + cu - 1) / cu);  // first whole unit at or after xs
    if (ub > 16) ub = 16;
    S.pus = j * 16 + ub;
    S.pnch = (nj * 16 - S.pus) * OKC_PBPQ;
    S.wtotB = (uint32_t)S.wcpB[j] + (uint32_t)ub * cu;  // the static part's total
  }
#endif
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);""")
# ---- weight producer: after its static stages, claim pooled chunks
rep("""  run(0x7fffffff);
}""", """  run(0x7fffffff);
#if OKC_PBP
  {  // pooled phase-B chunks: claim one when its first weight slot is free, post it, stream its 4 stages
    const int nch = S.pnch, us = S.pus;
    for (int m = 0;; ++m) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 7000 + m);
      int k = nch > 0 ? atomicAdd(p.ctr + 1, 1) : nch;
      if (k >= nch) k = -1;
      S.pq[m & 15] = k;
      asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(m + 1) : "memory");
      if (k < 0) break;
      const int u = us + k / OKC_PBPQ, j = u >> 4, ub = u & 15;
      for (int st = (k % OKC_PBPQ) * (16 / OKC_PBPQ); st < (k % OKC_PBPQ + 1) * (16 / OKC_PBPQ); ++st, ++n) {
        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 7100 + st);
        uint64_t* bar = S.bars + BW_F + ws;
        const unsigned char* src = p.wBs + ((size_t)(((S.jE[j] << 4) + ub) * 16 + st)) * (size_t)WGS_GB;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(WGS_GB) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes" L2H_SUFFIX " [%0], [%1], %2, [%3]" L2H_OPERAND ";\\n"
                     ::"r"(smem_u32(ring + ws * UNIT_BYTES)), "l"(src), "r"(WGS_GB), "r"(smem_u32(bar)) L2H_ARG : "memory");
        if (++ws == WGS_NS) { ws = 0; wph ^= 1; }
      }
    }
  }
#endif
}""")
# ---- x producer: after its static stages, follow the queue
rep("""      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
}""", """      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                   ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
      if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
    }
  }
#if OKC_PBP
  {  // pooled phase-B chunks, in the weight producer's posting order
    const int us = S.pus;
    int curj = -1, npad = 8;
    const __nv_bfloat16* jb = p.xB;
    for (int m = 0;; ++m) {
      for (;;) {
        int q;
        asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
        if (q > m) break;
        __nanosleep(32);
      }
      const int k = S.pq[m & 15];
      if (k < 0) break;
      const int u = us + k / OKC_PBPQ, j = u >> 4;
      for (int st = (k % OKC_PBPQ) * (16 / OKC_PBPQ); st < (k % OKC_PBPQ + 1) * (16 / OKC_PBPQ); ++st, ++n) {
        if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 8000 + st);
        if (j != curj) { curj = j; npad = ((S.jC[j] + 7) >> 3) << 3; jb = p.xB + (size_t)S.jrow[j] * HD; }
        while (ld_acquire(p.doneAs + j * 16 + st) < (OKC_XREL ? 32 : 8)) __nanosleep(32);
        uint64_t* bar = S.bars + BX_F + xs;
        const uint32_t bytes = (uint32_t)npad * 512u;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
                     ::"r"(smem_u32(xring + xs * WGS_XS)), "l"(jb + (size_t)st * npad * 256), "r"(bytes), "r"(smem_u32(bar)) : "memory");
        if (++xs == WGS_NX) { xs = 0; xph ^= 1; }
      }
    }
  }
#endif
}""")
# ---- consumers: the static loop of wgs_phase continues with the posted chunks (phase B), encoded as stage ranges
rep("""#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; } else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage
    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));""",
    """#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1, pm = 0;;) {
    if (gs >= ge) {  // [sp, g1) done: then [g0, sp); the bounds come back from smem (no extra live state)
      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);
      if (ge == a1 && sp > a0) { gs = a0; ge = sp; }
#if OKC_PBP
      else if (PB) {  // PBP: the next pooled chunk the weight producer claimed for this CTA (-1: none left)
        for (;;) {
          int q;
          asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
          if (q > pm) break;
          __nanosleep(32);
        }
        const int k = S.pq[pm & 15];
        ++pm;
        if (k < 0) break;
        gs = (S.pus + k / OKC_PBPQ) * 16 + (k % OKC_PBPQ) * (16 / OKC_PBPQ);
        ge = gs + 16 / OKC_PBPQ;
      }
#endif
      else break;
    }
    const int u = gs >> 4, s0 = gs & 15, s1 = min(16, s0 + (ge - gs));
    // a unit split between CTAs: its fixup slot is the CTA holding its first stage (PBP: -2, a pooled chunk)
    const int slot = (OKC_PBP && PB && u >= S.pus) ? -2
                   : (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));""")
# ---- a pooled chunk's partial sums: the whole-unit epilogue path, with red.add instead of stores into ybuf
rep("""__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {""",
    """__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4,
                                             bool pooled = false) {""")
rep("""      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
      }""", """      if (tk < cnt) {
#if OKC_PBP
        if (pooled) {  // a pooled chunk's share: added (ybuf is zero at launch start)
          atomicAdd(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
          atomicAdd(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
        } else
#endif
        {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
        }
      }""")
rep("""  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);""",
    """  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt], OKC_PBP && slot == -2);""")
# ---- ybuf of the pooled units is zeroed at launch start: every CTA zeroes a share (x producer, right after the
#      ranges), then counts itself into ctr[2] (release); the x producer acquires ctr[2] == grid before its phase-B
#      tiles and arrives on S.pzbar; the consumers wait on it once, before their first pooled chunk's red.adds
rep("  int pq[16];         // PBP: posted chunk ids (-1: pool empty)",
    "  int pq[16];         // PBP: posted chunk ids (-1: pool empty)\n  uint64_t pzbar;     // PBP: every CTA's pooled-slice zeroing is visible (x producer -> consumers)")
rep("    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);",
    "    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);\n"
    "#if OKC_PBP\n    mbar_init(&S.pzbar, 1);\n#endif")
rep("__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n",
    "__device__ void wgs_ranges(const Params& p, Smem& S);  // below (needs the cost tables)\n"
    "#if OKC_PBP\n__device__ __forceinline__ void wgs_pbp_zero(const Params& p, const Smem& S);  // below\n#endif\n")
rep("""__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {""", """#if OKC_PBP
// this CTA's share of the pooled phase-B units' ybuf slices (their chunks red.add into them) to zero, by the weight
// producer's idle lanes 1..31 after the gather join (off the start-up chain); then the CTA counts itself into ctr[2]
__device__ __forceinline__ void wgs_pbp_zero(const Params& p, const Smem& S) {
  const int ln = (threadIdx.x & 31) - 1, nj = S.njF + S.njS, us = S.pus, ue = nj * 16;  // lanes 1..31 of a warp
  int tot = 0;  // items: (pooled unit, token, float4 column), unit-major
  for (int u = us; u < ue; ++u) tot += S.jC[u >> 4] * 64;
  const int i0 = (int)((long long)tot * blockIdx.x / gridDim.x), i1 = (int)((long long)tot * (blockIdx.x + 1) / gridDim.x);
  int base = 0;
  for (int u = us; u < ue && base < i1; ++u) {
    const int j = u >> 4, n = S.jC[j] * 64;
    const int a = max(i0, base), b = min(i1, base + n);
    for (int i = a + ln; i < b; i += 31) {
      const int r = i - base;
      reinterpret_cast<float4*>(p.ybuf + (size_t)(S.jS[j] + (r >> 6)) * HD + (u & 15) * 256)[r & 63] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    base += n;
  }
  __syncwarp(0xfffffffeu);
  if (ln == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\\n" ::"l"(p.ctr + 2) : "memory");
}
#endif
__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {""")

rep("""#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
  if ((threadIdx.x & 31) != 0) return;
#endif
  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;""", """#else
  WS_JOIN();  // routing tables and this CTA's stage ranges are ready
#if OKC_PBP && !OKC_PBPZF
  if ((threadIdx.x & 31) != 0) {  // (idle lanes 1..31) this CTA's pooled slices to zero, then (lane 1) wait until
    wgs_pbp_zero(p, S);            // every CTA's are and tell the consumers
    if ((threadIdx.x & 31) != 1) return;
    while (ld_acquire(p.ctr + 2) < (int)gridDim.x) __nanosleep(128);
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(smem_u32(&S.pzbar)) : "memory");
    return;  // (lane 0 never waits for this lane: no reconvergence after an exiting branch)
  }
#endif
  if ((threadIdx.x & 31) != 0) return;
#endif
  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;""")
rep("""        const int k = S.pq[pm & 15];
        ++pm;
        if (k < 0) break;
        gs = (S.pus + k / OKC_PBPQ) * 16 + (k % OKC_PBPQ) * (16 / OKC_PBPQ);""", """        const int k = S.pq[pm & 15];
        ++pm;
        if (k < 0) break;
        if (PB && !OKC_PBPZF) mbar_wait(&S.pzbar, 0);  // the pooled slices are zero everywhere (completes once; later waits return at once)
        gs = (S.pus + k / OKC_PBPQ) * 16 + (k % OKC_PBPQ) * (16 / OKC_PBPQ);""")
rep("    if (i0 < 2 && fpass) p.ctr[i0] = 0;", "    if (i0 < (OKC_PBP ? 3 : 2) && fpass) p.ctr[i0] = 0;")
# ---- PBPZF (v1): instead, the final pass clears every ybuf row it read (each route row is read by exactly one CTA)
rep("""      if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }""", """      if (fpass) *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
#if OKC_PBP && OKC_PBPZF && !OKC_PBPZB
      if (fpass) {  // this thread's 8 columns of the token's rows back to zero
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
            float4* dst = reinterpret_cast<float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
            dst[0] = make_float4(0.f, 0.f, 0.f, 0.f);
            dst[1] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
      }
#endif
      CTA_SYNC();  // red is reused by the next token
#if OKC_PBP && OKC_PBPZF && OKC_PBPZB
      if (fpass && tid == 0) {  // every thread has read the token's rows (barrier above): one bulk store of zeros per row
        asm volatile("fence.proxy.async.global;\\n" ::: "memory");
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0)
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\\n"
                         ::"l"(p.ybuf + (size_t)qv[sl] * HD), "r"(smem_u32(red + 16384)), "r"(HD * 4) : "memory");
        asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory");
      }
#endif
    }
#if OKC_PBP && OKC_PBPZF && OKC_PBPZB
    if (fpass && tid == 0) asm volatile("cp.async.bulk.wait_group 0;\\n" ::: "memory");  // (before the CTA exits)
#endif""")
# the zeroed smem block (ring offset 64 KB, past the reduction scratch), before the token loop
rep("""    const int tk_beg = fpass ? (int)blockIdx.x : ((int)blockIdx.x < p.M ? (int)blockIdx.x : 0);
    const int tk_end = fpass ? p.M : tk_beg + 1;
    for (int tk = tk_beg; tk < tk_end; tk += gridDim.x) {
      int qv[8];""", """    const int tk_beg = fpass ? (int)blockIdx.x : ((int)blockIdx.x < p.M ? (int)blockIdx.x : 0);
    const int tk_end = fpass ? p.M : tk_beg + 1;
#if OKC_PBP && OKC_PBPZF && OKC_PBPZB
    if (fpass) {  // 16 KB of zeros for the bulk clears (visible to the async proxy after the loop's first barrier)
      reinterpret_cast<float4*>(red + 16384)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);
      reinterpret_cast<float4*>(red + 16384)[tid + NT] = make_float4(0.f, 0.f, 0.f, 0.f);
      asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory");
    }
#endif
    for (int tk = tk_beg; tk < tk_end; tk += gridDim.x) {
      int qv[8];""")
# ---- the previous segment's deferred flush is NOT run inside a pooled chunk: a static split unit's designated finisher
#      (phase B: the share holding stage 0, at this CTA's static end) would read its fixups mid-stream (useg: flush p90
#      0.9 -> 3.5-4.5 us); its rows are needed only after the grid barrier, so it waits for the end-of-phase flush
rep("        if (FIRST && ci == OKC_WGSFCI && pd.kind) {",
    "        if (FIRST && ci == OKC_WGSFCI && pd.kind && !(OKC_PBP && OKC_PBPDF && PB && slot == -2)) {")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_PBP =", dflt, "PBPF =", pbpf)
