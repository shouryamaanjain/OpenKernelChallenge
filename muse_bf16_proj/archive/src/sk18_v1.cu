// Stream-K skinny kernel (m <= 8). The units of the weight (strip-major: u = strip * KB + kb) are split evenly
// over G CTAs, one per SM, so every SM streams the same number of bytes whatever the strip count (qkv has 144
// strips, the sliced unpooler 64). Per-warp cp.async rings, decode and escape corrections as in sk15: warp w of
// a CTA handles its units w, w + 16, ... Strips that a CTA covers only in part are summed across CTAs with fp32
// atomics into a workspace; the CTA whose units complete a strip (its counter reaches KB) converts the strip and
// leaves the workspace and counter at zero for the next call.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace sk18 {
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ uint32_t lds32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
  return v;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
  return r;
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void red4(float* p, float4 v) {
  asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

constexpr int NW = 16, RS = 20, SEGF = 8 * RS;
constexpr int SLOT = 1536 + 1024;   // per warp: unit planes (3 x 512 B) + x fragments (32 lanes x 32 B)

// dynamic smem: [NW][R][SLOT] ring, slots[NW][MAXSEG][SEGF] floats, records [NW][512 B]
template <int R, int MAXSEG, bool ROUTER>
__global__ void __launch_bounds__(512, 1)
kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x, void* __restrict__ out,
     const uint32_t* __restrict__ esc, float* __restrict__ ws, int* __restrict__ cnt,
     int m, int U, int kbs, int K, int N, uint32_t base4, uint32_t base4b) {
  extern __shared__ __align__(128) unsigned char smem[];
  const int c = blockIdx.x, G = gridDim.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int KB = 1 << kbs;
  const int beg = (int)(((long long)c * U) / G), end = (int)(((long long)(c + 1) * U) / G);
  const int nu = (end - beg - warp + NW - 1) / NW;   // units of this warp: beg + warp + NW n < end
  const int g = lane >> 2, cc = lane & 3;
  const __nv_bfloat16* xrow = x + (size_t)(g < m ? g : m - 1) * K + cc * 16;
  const uint8_t* wl = w + (size_t)(beg + warp) * 1536 + lane * 16;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(smem) + warp * (R * SLOT);
  float* slots = (float*)(smem + NW * R * SLOT);
  float* myslot = slots + warp * (MAXSEG * SEGF);
  const uint32_t recs = (uint32_t)__cvta_generic_to_shared(smem) + NW * R * SLOT + NW * MAXSEG * SEGF * 4 + warp * 512;
  auto issue = [&](int n) {
    const uint32_t sb = ring + (n % R) * SLOT;
    const uint8_t* p = wl + (size_t)(NW * n) * 1536;
    cp16(sb + lane * 16, p); cp16(sb + 512 + lane * 16, p + 512); cp16(sb + 1024 + lane * 16, p + 1024);
    const int kb = (beg + warp + NW * n) & (KB - 1);
    const __nv_bfloat16* xp = xrow + (ROUTER ? (kb >> 1) : kb) * 64;
    if (g < m) { cp16(sb + 1536 + lane * 32, xp); cp16(sb + 1536 + lane * 32 + 16, xp + 8); }
  };
  const int xl = ((g < m ? g : m - 1) * 4 + cc) * 32;   // x fragment of this lane's token, copied by lane (min(g, m-1), cc)
  cp16(recs + lane * 16, esc + (((size_t)c * NW + warp) * 32 + lane) * 4);
#pragma unroll
  for (int n = 0; n < R; n++) {
    if (n < nu) issue(n);
    cp_commit();
  }
  if (MAXSEG > 1) {
    for (int i = lane; i < MAXSEG * SEGF; i += 32) myslot[i] = 0.f;
  }
  const int strip0 = beg >> kbs;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  int cur = 0;
  const int o0 = (2 * cc) * RS + g, o1 = (2 * cc + 1) * RS + g;
  uint32_t rec0 = 0xFFFFFFFFu, rec1 = 0u, rnext = 0xFFFFFFFFu;
  int eidx = 0;
  for (int n = 0; n < nu; n++) {
    cp_wait<R - 1>();
    __syncwarp();
    if (n == 0) {
      rec0 = lds32(recs + lane * 16); rec1 = lds32(recs + lane * 16 + 4);
      rnext = __shfl_sync(0xffffffffu, rec0, 0);
    }
    const uint32_t sb = ring + (n % R) * SLOT;
    const uint4 w0 = lds128(sb + lane * 16), w1 = lds128(sb + 512 + lane * 16), w2 = lds128(sb + 1024 + lane * 16);
    const uint4 x0 = lds128(sb + 1536 + xl), x1 = lds128(sb + 1536 + xl + 16);
    const int u = beg + warp + NW * n;
    const int kb = u & (KB - 1);
    if (MAXSEG > 1) {
      const int seg = (u >> kbs) - strip0;
      if (seg != cur) {
        float* sl = myslot + cur * SEGF;
        sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        cur = seg;
      }
    }
    uint32_t b4 = base4;
    if (ROUTER) b4 = (kb & 1) ? base4b : base4;
    uint32_t a[16];
    const uint32_t lg[4] = {w0.x, w0.y, w0.z, w0.w}, lg8[4] = {w1.x, w1.y, w1.z, w1.w}, cw[4] = {w2.x, w2.y, w2.z, w2.w};
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const uint32_t hg = (cw[s] & 0x07070707u) + b4 + ((cw[s] & 0x08080808u) << 4);
      const uint32_t hg8 = ((cw[s] >> 4) & 0x07070707u) + b4 + (cw[s] & 0x80808080u);
      a[4 * s + 0] = prmt(lg[s], hg, 0x5140);
      a[4 * s + 1] = prmt(lg8[s], hg8, 0x5140);
      a[4 * s + 2] = prmt(lg[s], hg, 0x7362);
      a[4 * s + 3] = prmt(lg8[s], hg8, 0x7362);
    }
    const uint32_t xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
    for (int s = 0; s < 4; s++) mma16816(acc, a[4 * s], a[4 * s + 1], a[4 * s + 2], a[4 * s + 3], xw[2 * s], xw[2 * s + 1]);
    // escapes of this unit: exact correction (+w*x - v*x)
    while ((rnext & 0xFFu) == (uint32_t)n) {
      const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, rec1, eidx) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31, sq = e >> 3, q = (e >> 1) & 3, h = e & 1;
      const uint32_t hb = (r0 >> 18) & 0xFFu;
      const uint32_t wv = (hb << 8) | lbv;
      const uint32_t nv = ((((hb & 0x80u) | (b4 & 0x7Fu)) << 8) | lbv) ^ 0x8000u;
      uint32_t b0 = 0, b1 = 0;
#pragma unroll
      for (int s2 = 0; s2 < 4; s2++)
        if (s2 == sq) { b0 = xw[2 * s2]; b1 = xw[2 * s2 + 1]; }
      uint32_t aw[4] = {0u, 0u, 0u, 0u}, av[4] = {0u, 0u, 0u, 0u};
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 4; q2++)
          if (q2 == q) { aw[q2] = h ? (wv << 16) : wv; av[q2] = h ? (nv << 16) : nv; }
      }
      mma16816(acc, aw[0], aw[1], aw[2], aw[3], b0, b1);
      mma16816(acc, av[0], av[1], av[2], av[3], b0, b1);
      eidx++;
      rnext = eidx < 32 ? __shfl_sync(0xffffffffu, rec0, eidx & 31) : 0xFFFFFFFFu;
    }
    __syncwarp();
    if (n + R < nu) issue(n + R);
    cp_commit();
  }
  {
    float* sl = myslot + cur * SEGF;
    sl[o0] = acc[0]; sl[o1] = acc[1]; sl[o0 + 8] = acc[2]; sl[o1 + 8] = acc[3];
  }
  __syncthreads();
  const int slast = (end - 1) >> kbs;
  const int nseg = slast - strip0 + 1;
  const int mo4 = m * 4, nout4 = nseg * mo4;
  auto partial = [&](int strip) { return (strip << kbs) < beg || ((strip + 1) << kbs) > end; };
  auto sum16 = [&](int sg, int t, int r0) {
    float4 v = *(const float4*)&slots[sg * SEGF + t * RS + r0];
#pragma unroll
    for (int ww = 1; ww < NW; ww++) {
      const float4 v2 = *(const float4*)&slots[(ww * MAXSEG + sg) * SEGF + t * RS + r0];
      v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w;
    }
    return v;
  };
  // strips this CTA owns whole: straight to the output
  for (int ob = threadIdx.x; ob < nout4; ob += NW * 32) {
    const int sg = ob / mo4, rem = ob - sg * mo4, t = rem >> 2, r0 = (rem & 3) * 4;
    const int strip = strip0 + sg;
    if (partial(strip)) continue;
    const float4 v = sum16(sg, t, r0);
    if (ROUTER) {
      *(float4*)((float*)out + (size_t)t * N + strip * 16 + r0) = v;
    } else {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y), p1 = __floats2bfloat162_rn(v.z, v.w);
      *(uint2*)((__nv_bfloat16*)out + (size_t)t * N + strip * 16 + r0) = make_uint2(*(uint32_t*)&p0, *(uint32_t*)&p1);
    }
  }
  // strips shared with neighbouring CTAs (at most the first and the last): warp 0 adds this CTA's part into a 64-bit
  // word per output, (count << 56) + sum in 2^-30 fixed point, with one atomic; the contribution that brings the count
  // to the strip's number of CTAs gets the complete sum back, writes the output and clears the word for the next call.
#ifndef SK18_ABL
#define SK18_ABL 0
#endif
  if (warp != 0 || (SK18_ABL & 8)) return;
  const bool pf = partial(strip0), pl = slast != strip0 && partial(slast);
  if (!pf && !pl) return;
  auto cta_of = [&](int u) { return (int)((((long long)u + 1) * G - 1) / U); };
  // issue every atomic of both strips before looking at any result: one round trip in all
  unsigned long long add[2][4], old[2][4];
  int sgk[2], nck[2];
  const int l = lane, t = l >> 2, r0 = (l & 3) * 4;
#pragma unroll
  for (int k = 0; k < 2; k++) {
    sgk[k] = k ? nseg - 1 : 0;
    const int strip = strip0 + sgk[k];
    nck[k] = cta_of(((strip + 1) << kbs) - 1) - cta_of(strip << kbs) + 1;
    if ((k ? pl : pf) && l < mo4) {
      const float4 v = sum16(sgk[k], t, r0);
      const float vv[4] = {v.x, v.y, v.z, v.w};
      unsigned long long* wp = (unsigned long long*)ws + ((size_t)strip * 8 + t) * 16 + r0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        add[k][j] = (1ull << 56) + (unsigned long long)__double2ll_rn((double)vv[j] * 1073741824.0);
        old[k][j] = atomicAdd(wp + j, add[k][j]);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    if (!((k ? pl : pf) && l < mo4)) continue;
    const int strip = strip0 + sgk[k];
    unsigned long long* wp = (unsigned long long*)ws + ((size_t)strip * 8 + t) * 16 + r0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      if ((int)((old[k][j] + (1ull << 55)) >> 56) + 1 == nck[k]) {
        const long long tot = (long long)(old[k][j] + add[k][j] - ((unsigned long long)nck[k] << 56));
        const float o = (float)((double)tot * (1.0 / 1073741824.0));
        wp[j] = 0ull;
        if (ROUTER) ((float*)out)[(size_t)t * N + strip * 16 + r0 + j] = o;
        else ((__nv_bfloat16*)out)[(size_t)t * N + strip * 16 + r0 + j] = __float2bfloat16_rn(o);
      }
    }
  }
}
}  // namespace sk18

void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt,
              int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int kbs = 31 - __builtin_clz((int)KB);
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int U = (int)(S * KB);
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u, b4b = (uint32_t)baseb * 0x01010101u;
#define SK18(r, ms, ro)                                                                                        \
  if (R == r && maxseg == ms && router == ro) {                                                                \
    auto kf = sk18::kern<r, ms, ro>;                                                                           \
    const int smem = sk18::NW * r * sk18::SLOT + sk18::NW * ms * sk18::SEGF * 4 + sk18::NW * 512 + 16;          \
    static bool init = false;                                                                                  \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }   \
    kf<<<(int)G, 512, smem, st>>>(wp, xp, out.data_ptr(), ep, ws.data_ptr<float>(), cnt.data_ptr<int>(), m, U, kbs, K, N, b4, b4b); \
    return;                                                                                                    \
  }
  SK18(3, 2, false) SK18(4, 2, false)
  SK18(3, 3, false) SK18(4, 3, false)
  SK18(3, 5, false) SK18(4, 5, false)
  SK18(3, 2, true) SK18(4, 2, true)
  TORCH_CHECK(false, "sk18: no instantiation for R=", R, " maxseg=", maxseg, " router=", router);
}
