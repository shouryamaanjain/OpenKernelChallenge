"""PFIN: the external WGS kernel's final pass runs BEFORE the grid barrier, per token, as soon as every route's
phase-B job is complete (hybrid file, _X_CUDA_SRC only; -DOKC_PFIN=1, default off).

Phase B publishes job completion: every phase-B unit-warpgroup epilogue (whole units: deferred kind-1 flush like
phase A's doneAs; split units: the finisher after its read-back epilogue) adds 1 to doneB[job] with a GPU-scope
release, 64 = 16 units x 4 warpgroups = every y row of the job final. A CTA that has finished its phase-B work takes
its tokens (blockIdx.x + i G, as the old final pass did), waits (warp 0: lane-parallel job search, lane 0 acquire
poll) until each route's job reached 64, and runs the same two-pass final (sums of squares, then the weighted sum).
Most tokens are done during the phase-B end spread; the barrier and the flag zeroing follow, the post-barrier final
is skipped. Grid-80 emulation: the kernel ended ~11.6 us after the last phase-B unit at bs 256 (barrier + 3 tokens).

usage: python tools/patch_pfin.py in.py out.py"""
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


# 0. the knob
rep("#define OKC_WGSFINSS 1", "#ifndef OKC_PFIN\n#define OKC_PFIN 0  // tools/patch_pfin.py: 1 per-unit doneB releases, 2 per-token final before the barrier, 4 per-CTA doneB publish\n#endif\n#define OKC_WGSFINSS 1")
# 1. Params / host
rep("  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)",
    "  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n"
    "  int* doneB;                            // PFIN: per job, phase-B unit-warpgroup epilogues done (64 = job's y final)")
rep("  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;",
    "  p.doneAs = reinterpret_cast<int*>(p.ybuf + (size_t)okc::EMAX * okc::HD + (size_t)2 * okc::WGS_SLOTS * 4 * okc::WGS_FIXW) + 2 * okc::WGS_SLOTS * 4;\n"
    "  p.doneB = ib + 8 + 256;  // (free between doneA [8, 8 + JMAX) and xready [520, ...))\n"
    "  static_assert(okc::JMAX <= 256, \"doneB slot\");")
rep("  p.xready = nullptr;\n  p.doneAs = nullptr;", "  p.xready = nullptr;\n  p.doneAs = nullptr;\n  p.doneB = nullptr;")
# 2. whole phase-B units: deferred doneB release (kind 1), as phase A's doneAs
rep("  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred",
    "  if (!PB || (OKC_PFIN & 1)) pd = WgsPend{1, u, -1, 0};  // the doneA (PFIN 1: doneB) release waits until the stores are done: deferred\n"
    "  if (PB && (OKC_PFIN & 4) && wt == 0) atomicAdd(&S.dync[j], 1);  // PFIN 4: counted, published once per CTA")
rep("""    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;""", """    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(PB ? p.doneB + j : p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;""")
# 3. split phase-B units: the finisher publishes after its epilogue
rep("""    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
  }
}""", """    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
  } else if (OKC_PFIN & 1) {
    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneB + j), "r"(1) : "memory");
  } else if (OKC_PFIN & 4) {
    if (wt == 0) atomicAdd(&S.dync[j], 1);  // PFIN 4: counted, published once per CTA
  }
}""")
# 4. the per-token final before the grid barrier
rep("""  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();""", """#if OKC_WGS && OKC_WGSFINSS && (OKC_PFIN & 2) && !OKC_FIN2
  // PFIN: this CTA's tokens, each once its routes' phase-B jobs are complete (doneB = 64), before the grid barrier
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);  // (the rings are idle now)
    const int lane = tid & 31, warp = WARP_IDX(tid);
    const int nj = S.njF + S.njS;
#pragma unroll 1
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
      if (warp == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          if (qv[sl] < 0) continue;  // (uniform)
          int jj = -1;
          for (int j = lane; j < nj; j += 32)
            if (S.jS[j] <= qv[sl] && qv[sl] < S.jS[j] + S.jC[j]) jj = j;
          const unsigned m = __ballot_sync(0xffffffffu, jj >= 0);
          if (m == 0u) continue;
          jj = __shfl_sync(0xffffffffu, jj, __ffs(m) - 1);
          if (lane == 0) { while (ld_acquire(p.doneB + jj) < 64) __nanosleep(64); }
          __syncwarp();
        }
      }
      CTA_SYNC();  // (warp 0's acquires, then every thread's y reads)
      float ps[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) {
        ps[sl] = 0.f;
        if (qv[sl] >= 0) {
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          ps[sl] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
      }
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
#pragma unroll
          for (int o = 16; o > 0; o >>= 1) ps[sl] += __shfl_xor_sync(0xffffffffu, ps[sl], o);
        }
      if (lane == 0) {
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) red[warp * 8 + sl] = ps[sl];
      }
      CTA_SYNC();
      if (tid < 8) {
        float tsum = 0.f;
        for (int w = 0; w < NW; ++w) tsum += red[w * 8 + tid];
        red[NW * 8 + tid] = tsum;
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
      for (int sl = 0; sl < 8; ++sl)
        if (qv[sl] >= 0) {
          const float r = p.topk_w[tk * 8 + sl] * rsqrtf(red[NW * 8 + sl] * (1.f / HD) + 1e-8f);
          const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)qv[sl] * HD) + tid * 2;
          const float4 a = __ldcg(src), b = __ldcg(src + 1);
          acc[0] += r * a.x; acc[1] += r * a.y; acc[2] += r * a.z; acc[3] += r * a.w;
          acc[4] += r * b.x; acc[5] += r * b.y; acc[6] += r * b.z; acc[7] += r * b.w;
        }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
        ow[i] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
      CTA_SYNC();  // red is reused by the next token
    }
  }
#endif
  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();""")
# 5. zero doneB with the other per-launch flags
rep("""    for (int i = i0; i < JMAX * 16; i += G * NT) if (fpass) p.doneAs[i] = 0;""",
    """    for (int i = i0; i < JMAX * 16; i += G * NT) if (fpass) p.doneAs[i] = 0;
#if OKC_PFIN
    for (int i = i0; i < JMAX; i += G * NT) if (fpass) p.doneB[i] = 0;
#endif""")
# 6. the post-barrier final pass is skipped under PFIN
rep("""#if OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  {""", """#if OKC_WGS && OKC_WGSFINSS
  // item = one token's whole row (thread = 8 columns): pass 1 sums each local route's y^2 over the row (warp
  // shuffles, then the 16 warps' partials through smem: the ring is free now), pass 2 re-reads the rows (L2 hits)
  if (!(OKC_PFIN & 2)) {""")

# 7. PFIN 4: per-job counts in S.dync (unused by WGS builds' phases), zeroed at start, published after phase B
rep("""#if SKDYN
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif""", """#if SKDYN || (OKC_PFIN & 4)
  for (int i = tid; i < JMAX; i += NT) S.dync[i] = 0;
#endif""")
rep("""    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
  }""", """    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
#if OKC_PFIN & 4
    // every phase-B epilogue of this CTA is done (the barrier orders its stores): one GPU-scope fence, then the
    // per-job counts as relaxed adds (a job is complete at 64 = 16 units x 4 warpgroups over all CTAs)
    CTA_SYNC();
    if (tid == 0) {
      __threadfence();
      const int nj = S.njF + S.njS;
      for (int j = 0; j < nj; ++j) { const int k = S.dync[j]; if (k) atomicAdd(p.doneB + j, k); }
    }
#endif
  }""")

out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
