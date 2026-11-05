"""SFIN: the external WGS kernel's final pass runs BEFORE the grid barrier, polling the y rows it needs (sentinel).

The W path ended with: last phase-B unit -> grid barrier (every CTA's arrival, fence + atomic + poll) -> zeroing of
the per-launch flags -> the final pass (per token: one L2 round trip for its routes' y rows, sums of squares, the
weighted sum) -> end: H200 xlab71 bs32 B done 106-110, barrier 111-113, final med 112.6 / max 115.5 us (~5.5 us after
the last unit; D1K's sentinel-polled combine needs ~2.3). With SFIN every CTA starts its final items (tokens
blockIdx.x + i G) as soon as its own phase B is done: each thread loads its slices of the token's route rows and
re-polls until no element holds the sentinel (0xFFFFFFFF, a NaN no finite y value has; the phase-B epilogue writes
every element of a local (token, route) row exactly once with a plain 4-byte store), so a token's final waits only for
its own routes' units, not for the whole grid. After the token's output the thread writes the sentinel back to the
slices it read (each row is read by exactly one CTA), so ybuf is all-sentinel again for the next launch. Then the grid
barrier and the flag zeroing as before (the barrier now follows the final). No FWARM dry pass under SFIN. ybuf is
sentinel-filled at scratch allocation (harmless for the other builds: they write every row they read).
-DOKC_SFIN=1 (default 0). Hybrid file: _X_CUDA_SRC + _X__make_scratch.
usage: python tools/patch_sfin.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_SFIN\n#define OKC_SFIN 0  // tools/patch_sfin.py: sentinel-polled final before the grid barrier\n#endif")
# the polled final (one function, forceinline: called once)
sfin_fn = r'''
#if OKC_SFIN
static_assert(OKC_WGS && OKC_WGSFINSS && OKC_FINLD, "SFIN: WGS + WGSFINSS + FINLD builds only");
constexpr uint32_t SFIN_S = 0xFFFFFFFFu;  // the y-row sentinel (a NaN no finite value has)
__device__ __forceinline__ bool sfin_miss(const float4& v) {
  return __float_as_uint(v.x) == SFIN_S || __float_as_uint(v.y) == SFIN_S || __float_as_uint(v.z) == SFIN_S ||
         __float_as_uint(v.w) == SFIN_S;
}
// this thread's two float4 of route row q, re-polled until complete
__device__ __forceinline__ void sfin_load(const Params& p, int q, int tid, float4& a, float4& b) {
  const float4* src = reinterpret_cast<const float4*>(p.ybuf + (size_t)q * HD) + tid * 2;
  for (int ns = 32;; ns = ns < 256 ? ns * 2 : 256) {
    a = __ldcg(src);
    b = __ldcg(src + 1);
    if (!sfin_miss(a) && !sfin_miss(b)) return;
    __nanosleep(ns);
  }
}
__device__ __forceinline__ void sfin_reset(const Params& p, int q, int tid) {
  float4* dst = reinterpret_cast<float4*>(p.ybuf + (size_t)q * HD) + tid * 2;
  const float s = __uint_as_float(SFIN_S);
  dst[0] = make_float4(s, s, s, s);
  dst[1] = make_float4(s, s, s, s);
}
__device__ __forceinline__ void sfin_final(const Params& p, Smem& S, float* red) {
  const int tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
  for (int tk = blockIdx.x; tk < p.M; tk += gridDim.x) {
    int qv[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];
    unsigned am = 0u;  // the token's local routes (uniform over the CTA)
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) am |= qv[sl] >= 0 ? 1u << sl : 0u;
    if (__popc(am) <= 4) {
      const int na = __popc(am);
      float4 ra[4], rb[4];
      float tw[4], ps4[4];
      int qa[4], sa[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) { qa[i] = -1; sa[i] = 0; }
      {
        int c = 0;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl)
          if (qv[sl] >= 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
              if (c == i) { qa[i] = qv[sl]; sa[i] = sl; }
            ++c;
          }
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        ra[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        rb[i] = ra[i];
        tw[i] = i < na ? __ldg(p.topk_w + tk * 8 + sa[i]) : 0.f;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (i < na) sfin_load(p, qa[i], tid, ra[i], rb[i]);
#pragma unroll
      for (int i = 0; i < 4; ++i)
        ps4[i] = ra[i].x * ra[i].x + ra[i].y * ra[i].y + ra[i].z * ra[i].z + ra[i].w * ra[i].w +
                 rb[i].x * rb[i].x + rb[i].y * rb[i].y + rb[i].z * rb[i].z + rb[i].w * rb[i].w;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) ps4[i] += __shfl_xor_sync(0xffffffffu, ps4[i], o);
      }
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) red[warp * 8 + i] = ps4[i];
      }
      CTA_SYNC();
      float acc[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[k] = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) tot += red[w * 8 + i];
        const float r = i < na ? tw[i] * rsqrtf(tot * (1.f / HD) + 1e-8f) : 0.f;
        acc[0] += r * ra[i].x; acc[1] += r * ra[i].y; acc[2] += r * ra[i].z; acc[3] += r * ra[i].w;
        acc[4] += r * rb[i].x; acc[5] += r * rb[i].y; acc[6] += r * rb[i].z; acc[7] += r * rb[i].w;
      }
      uint4 o;
      uint32_t* ow = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
        ow[k] = *reinterpret_cast<uint32_t*>(&v);
      }
      *reinterpret_cast<uint4*>(p.out + (size_t)tk * HD + tid * 8) = o;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (i < na) sfin_reset(p, qa[i], tid);
      CTA_SYNC();  // red is reused by the next token
      continue;
    }
    // more than 4 local routes: pass 1 polls and sums the squares, pass 2 re-reads (complete now), then reset
    float ps[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      ps[sl] = 0.f;
      if (qv[sl] >= 0) {
        float4 a, b;
        sfin_load(p, qv[sl], tid, a, b);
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
#pragma unroll
    for (int sl = 0; sl < 8; ++sl)
      if (qv[sl] >= 0) sfin_reset(p, qv[sl], tid);
    CTA_SYNC();  // red is reused by the next token
  }
}
#endif
'''
rep("template <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {",
    sfin_fn + "template <bool BIG>\n__global__ void __launch_bounds__(NTL, 1) moe_fused(Params p) {")
# the FWARM loop's closing brace at the kernel's end
rep("#if OKC_FWARM\n  }  // fpass\n#endif", "#if OKC_FWARM && !OKC_SFIN\n  }  // fpass\n#endif")
# moe_fused: the polled final before the barrier; the old barrier / FWARM / final compiled out under SFIN
old_bar = """  CTA_SYNC();
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
#if OKC_FWARM"""
new_bar = """  CTA_SYNC();
#if OKC_SFIN
  sfin_final(p, S, reinterpret_cast<float*>(xbuf));  // (the ring is free: phase B is over on this CTA)
  CTA_SYNC();
#endif
  if (tid == 0) {
    int* bc = p.ctr + 4 + (S.gen & 1);
    __threadfence();
    const int old = atomicAdd(bc, 1);
    if (old == (int)gridDim.x - 1) atomicAdd(p.ctr + 3, 1);
#if OKC_FWARM && !OKC_SFIN"""
rep(old_bar, new_bar)
rep("""#if OKC_FWARM
  CTA_SYNC();
#pragma unroll 1
  for (int fpass = S.fwarm ? 0 : 1; fpass < 2; ++fpass) {
  if (fpass == 1) {""", """#if OKC_FWARM && !OKC_SFIN
  CTA_SYNC();
#pragma unroll 1
  for (int fpass = S.fwarm ? 0 : 1; fpass < 2; ++fpass) {
  if (fpass == 1) {""")
rep("""  CTA_SYNC();
  DBG(4);
#if OKC_FWARM
  }
#else
  constexpr int fpass = 1;
#endif""", """  CTA_SYNC();
  DBG(4);
#if OKC_FWARM && !OKC_SFIN
  }
#else
  constexpr int fpass = 1;
#endif""")
# the old final (after the zeroing) is skipped under SFIN
rep("""  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_WGS && OKC_WGSFINSS""", """  // final: out[t] = sum_s w * rsqrt(ss/HD + eps) * ybuf[pos]
#if OKC_SFIN
  // (SFIN: done before the barrier)
#elif OKC_WGS && OKC_WGSFINSS""")
out = full[:_a] + src + full[_b:]
# scratch: ybuf holds the sentinel from the start (scratch[1] = ss (EMAX) + ybuf (EMAX x HIDDEN) + fixups)
old_sc = """    return [torch.zeros(8 + 1024 + _X_EMAX, dtype=torch.int32, device=dev),
            torch.zeros(_X_EMAX + _X_EMAX * _X_HIDDEN + _X_WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((_X_EMAX + 2 * _X_WGS_XROWS) * _X_HIDDEN, dtype=torch.bfloat16, device=dev)]"""
new_sc = """    s1 = torch.zeros(_X_EMAX + _X_EMAX * _X_HIDDEN + _X_WGS_FIXF, dtype=torch.float32, device=dev)
    # SFIN: ybuf all-sentinel; the kernel's ybuf starts at its OWN EMAX (MMAX x 8: MAIN 3072, W32 256), and the fixups /
    # doneAs counters follow it, so the fill must use the layout of the build that owns this scratch (emax)
    e = _X_EMAX if emax is None else emax
    s1.view(torch.int32)[e:e + e * _X_HIDDEN] = -1  # (other builds write every row they read)
    return [torch.zeros(8 + 1024 + _X_EMAX, dtype=torch.int32, device=dev), s1,
            torch.zeros((_X_EMAX + 2 * _X_WGS_XROWS) * _X_HIDDEN, dtype=torch.bfloat16, device=dev)]"""
assert out.count(old_sc) == 1
out = out.replace(old_sc, new_sc)
assert out.count("def _X__make_scratch(dev):") == 1
out = out.replace("def _X__make_scratch(dev):", "def _X__make_scratch(dev, emax=None):")
old_s32 = '"scratch32": _X__make_scratch(dev),'
assert out.count(old_s32) == 1
out = out.replace(old_s32, '"scratch32": _X__make_scratch(dev, 32 * 8),  # (W32: MMAX 32 -> EMAX 256)')
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
