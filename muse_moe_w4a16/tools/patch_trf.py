"""Patch a hybrid submission's external WGS kernel (_X_CUDA_SRC) with OKC_TRF (token-ready final; off unless
-DOKC_TRF=1): no grid barrier before the final pass. Every phase-B warpgroup epilogue of a unit (whole unit: deferred
like phase A's doneAs release; split unit: by its finisher) adds 1 to doneB[job] with a GPU-scope release, so a job's
y rows are complete at 16 units x 4 warpgroups = 64. A CTA that is done with phase B counts itself on ctr[6] (the last
one zeroes the phase A / B flags for the next launch: nothing reads them any more), then runs the final of each of its
tokens as soon as the token's local jobs reach 64 (acquire polls by warp 0), and counts itself out on ctr[7] (the last
one zeroes doneB and both counters and bumps the generation). On the H200 the barrier version ends ~9.5 us after the
last phase-B unit at bs 256 (barrier +1.8, final +7.7); here only the tokens of the last jobs wait.
doneB lives in the doneA slot area of scratch[0] (ib + 8 + 256, JMAX <= 248).
usage: python tools/patch_trf.py in.py out.py [default]  (default: OKC_TRF in the source, 0 = off)"""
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


rep("#ifndef OKC_FWARM\n", "#ifndef OKC_TRF\n#define OKC_TRF %d  // token-ready final (tools/patch_trf.py)\n#endif\n"
    "#ifndef OKC_TRFNS\n#define OKC_TRFNS 64  // TRF: poll interval (ns) for a token's jobs\n#endif\n#ifndef OKC_FWARM\n" % dflt)
rep("  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n",
    "  int* doneAs;                           // WGS: per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)\n"
    "  int* doneB;                            // TRF: per job, phase-B warpgroup epilogues done (64 = the job's y rows final)\n")
rep("  p.xready = ib + 8 + 512;\n", "  p.xready = ib + 8 + 512;\n  p.doneB = ib + 8 + 256;\n")
rep("  p.doneAs = nullptr;\n", "  p.doneAs = nullptr;\n  p.doneB = nullptr;\n")
# whole phase-B units: the doneB release is deferred like phase A's doneAs release
rep("  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred\n",
    "  if (!PB || OKC_TRF) pd = WgsPend{1, u, -1, 0};  // the doneA (TRF: doneB) release waits until the stores are done: deferred\n")
# wgs_flush kind 1 (the first of the two identical release lines)
k1 = """  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");"""
rep(k1, """  if (pd.kind == 1) {
    // release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
    // acquire. Unit ub wrote inter columns ub*128 .. +127: half of phase B stage ub / 2 (TRF phase B: the job's doneB)
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(PB ? p.doneB + j : p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");""")
# split-unit finisher: phase B counts the warpgroup's rows into doneB
rep("""  if (wt == 0) *fc = 0;
  if (!PB) {
#if OKC_XREL
    xrel_enqueue(S, j * 16 + (ub >> 1));
#else
    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
  }
}""", """  if (wt == 0) *fc = 0;
  if (!PB) {
#if OKC_XREL
    xrel_enqueue(S, j * 16 + (ub >> 1));
#else
    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
  }
#if OKC_TRF
  if (PB) {  // this warpgroup's rows of the unit are final: pairs with the token-ready final's acquire
    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneB + j), "r"(1) : "memory");
  }
#endif
}""")
# the end of the kernel: TRF replaces the grid barrier + flag zeroing + final pass
bar = """  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();"""
trf = r"""#if OKC_TRF
  // token-ready final (no grid barrier; see tools/patch_trf.py)
  static_assert(JMAX <= 248, "TRF: doneB sits in the doneA slot area");
  CTA_SYNC();
  if (tid == 0) {  // this CTA's phase B is over (its stores ordered before by the barrier)
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(p.ctr + 6) : "memory");
    S.wglast[0] = old == (int)gridDim.x - 1;
  }
  CTA_SYNC();
  DBG(4);
  if (S.wglast[0]) {  // phases A and B are over everywhere: zero their flags for the next launch
    if (tid < 2) p.ctr[tid] = 0;
    for (int i = tid; i < JMAX; i += NT) { p.doneA[i] = 0; p.xready[i] = 0; }
    for (int i = tid; i < JMAX * 16; i += NT) p.doneAs[i] = 0;
  }
  {
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    const int nj = S.njF + S.njS;
    for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
      if (warp == 0) {  // lane s < 8: the job of route s; wait until its y rows are final
        const int q = lane < 8 ? (int)S.pos[tk * 8 + lane] : -1;
        int jq = -1;
#pragma unroll 1
        for (int s = 0; s < 8; ++s) {
          const int qs = __shfl_sync(0xffffffffu, q, s);
          if (qs < 0) continue;  // (uniform)
#pragma unroll 1
          for (int j0 = 0; j0 < nj; j0 += 32) {
            const int j = j0 + lane;
            const bool hit = j < nj && S.jS[j] <= qs && qs < S.jS[j] + S.jC[j];
            const unsigned b = __ballot_sync(0xffffffffu, hit);
            if (b) { if (lane == s) jq = j0 + __ffs(b) - 1; break; }
          }
        }
        if (jq >= 0) {
          while (ld_acquire(p.doneB + jq) < 64) __nanosleep(OKC_TRFNS);
        }
        __syncwarp();
      }
      CTA_SYNC();
      int qv[8];
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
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
        if (qv[sl] >= 0) {  // uniform over the CTA (one token)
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
  if (tid == 0) {  // this CTA is done reading doneB (the barrier above orders every thread's reads before)
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(p.ctr + 7) : "memory");
    S.wglast[1] = old == (int)gridDim.x - 1;
  }
  CTA_SYNC();
  if (S.wglast[1]) {  // every CTA is out: doneB and the counters for the next launch, then the generation
    for (int i = tid; i < JMAX; i += NT) p.doneB[i] = 0;
    if (tid == 0) { p.ctr[6] = 0; p.ctr[7] = 0; atomicAdd(p.ctr + 3, 1); }
  }
#else
"""
rep(bar, trf + bar)
rep("  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered\n",
    "#endif  // OKC_TRF\n  DBG(5);  // nothing to reset at exit: the flags were zeroed after the barrier, ss is double buffered\n")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_TRF =", dflt)
