// rrz (from scratch/agent_router, Oct 27): register-direct router (rd::rrt structure) on lossless escape-free 13-bit
// hi / lo units (pack_z13 in prepare()).
#ifndef RRZ_LIST
#define RRZ_LIST RRZW(2, 16, 8, 4, 128, 1) RRZW(2, 16, 8, 4, 160, 1) RRZW(4, 16, 8, 8, 425, 1)
#endif
// agent_router rrz: rd::rrt (register-direct router, one-shot loads, cluster K split, owner-distributed DSMEM sum) on
// 13-bit lossless hi / lo units instead of uncompressed BF16: per lane and unit 32 low bytes (exponent LSB + mantissa,
// verbatim), 32 nibbles (exponent >> 1 minus a per-matrix base; the 16-value window covers every hi / lo value of the
// router, so there are no escapes; prepare() rejects the candidate otherwise; in lo, nibble 0 codes an exact zero)
// and 32 sign bits. 1664 B per unit
// (BF16: 2048 B), 6.8 MB for the whole router instead of 8.4 MB.
// Per warp block (KU k-blocks, NU = 2 KU units, unit n = 2 j + h, h = 0 hi / 1 lo): NU x [3 planes x 32 lanes x 16 B]
// (plane 0: low bytes 0-15, 1: low bytes 16-31, 2: nibble bytes), then the sign words [32 lanes][NU] u32.
// Lane decode of 4 weights (A elements 4i..4i+3): HB = (nibbles & 0x0F0F0F0F) + base4 + (signs << (7 - i) & 0x80808080),
// then two PRMT with the low bytes give the two A registers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace arz {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint2 ldw2(const void* p) {
  uint2 v; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}
DEV void push4(uint32_t loc, uint32_t rbar_s, int o, float4 v) {
  uint32_t dst, bar;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
DEV void add4(float4& v, const float4 u) { v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
// 13-bit unit (lane part) -> the 16 A registers of mma m16n8k16 (perm layout, as bf16_units). ZC (the lo matrix): nibble
// 0 is an exact zero (high byte = sign only; its low byte is 0) and nibbles 1..15 are exponent >> 1 = base + nibble,
// decoded branch-free: per byte (nibble != 0) * base.
template <int ZC>   // 0: plain window; 1: lo zero code, multiply form; 2: lo zero code, PRMT sign-replicated byte mask
DEV void z13_decode(uint32_t* a, const uint4 p0, const uint4 p1, const uint4 p2, const uint32_t G, const uint32_t B4) {
  const uint32_t L[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
  const uint32_t Nn[4] = {p2.x, p2.y, p2.z, p2.w};
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const uint32_t nb = ((i & 1) ? (Nn[i >> 1] >> 4) : Nn[i >> 1]) & 0x0F0F0F0Fu;
    const uint32_t sg = (G << (7 - i)) & 0x80808080u;
    uint32_t hb;
    if constexpr (ZC == 1) hb = nb + (((nb + 0x7F7F7F7Fu) & 0x80808080u) >> 7) * (B4 & 0xFFu) + sg;
    else if constexpr (ZC == 2) hb = ((nb + B4) & prmt(nb + 0x7F7F7F7Fu, 0u, 0xBA98u)) | sg;   // 0xFF per nonzero nibble byte
    else hb = nb + B4 + sg;
    a[2 * i] = prmt(L[i], hb, 0x5140);
    a[2 * i + 1] = prmt(L[i], hb, 0x7362);
  }
}

// WR > 1: a CTA holds WR strips (warp = wk WR + sr) whose warps of one k-range load the same x through L1
// OPT bits 4-5: launch-bounds min blocks per SM - 1 (keeps several CTAs per SM, so 16-CTA clusters co-reside);
// OPT 64 / 128: the lo units carry the zero code (multiply / PRMT-mask decode); otherwise no zero (z13_split re-split)
template <int MT, int S, int WK, int P, int OPT, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32, ((OPT >> 4) & 3) + 1) rrz(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K, uint32_t b4h, uint32_t b4l) {
  constexpr int KU = 128 / S / WK;     // k-blocks per warp
  constexpr int NU = 2 * KU;           // units per warp
  constexpr int NI = WR * MT * 32;     // float4 outputs of a CTA
  constexpr int OWN = NI / P;
  static_assert(NI % P == 0 && P <= S && KU * S * WK == 128 && (NU == 2 || NU == 4), "shape");
  constexpr bool NOOP = OPT & 1, REPI = (OPT & 8) && S > 1;
  constexpr int LZC = (OPT & 64) ? 1 : (OPT & 128) ? 2 : 0;   // lo zero code (pack_z13(.., lo_zero_code=True))
  constexpr int NH = (OPT & 256) ? 1 : 2;   // OPT 256: hi and lo into one accumulator chain (16 fewer registers at MT 4)
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1 (REPI: S)][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int wk = warp / WR, sr = warp % WR;
  const int grp = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + wk) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint8_t* wb = w + (size_t)((blockIdx.x * WK + wk) * WR + sr) * (NU * 1664);
  uint4 wv[NU][3];
  uint32_t sg[NU];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wb + n * 1536 + lane * 16;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
  if constexpr (NU == 2) {
    const uint2 s2 = ldw2(wb + NU * 1536 + lane * 8); sg[0] = s2.x; sg[1] = s2.y;
  } else {
    const uint4 s4 = ldw(wb + NU * 1536 + lane * 16); sg[0] = s4.x; sg[1] = s4.y; sg[2 % NU] = s4.z; sg[3 % NU] = s4.w;
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  if constexpr (!NOOP) order_point(m);
  if (S > 1) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[NH][MT][4];
#pragma unroll
  for (int h = 0; h < NH; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    uint32_t a[16];
    if (n & 1) z13_decode<LZC>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4l);
    else z13_decode<0>(a, wv[n][0], wv[n][1], wv[n][2], sg[n], b4h);
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[NH == 2 ? (n & 1) : 0][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++)
  {
    float4 v = make_float4(acc[0][i][0], acc[0][i][1], acc[0][i][2], acc[0][i][3]);
    if constexpr (NH == 2) add4(v, make_float4(acc[NH - 1][i][0], acc[NH - 1][i][1], acc[NH - 1][i][2], acc[NH - 1][i][3]));
    r4[wk * NI + (sr * MT + i) * 32 + lane] = v;
  }
  auto store = [&](int idx, float4 v) {
    const int ln = idx & 31, i = (idx >> 5) % MT, s_ = (idx >> 5) / MT;
    const int tok = 8 * i + 2 * (ln & 3), row = (grp * WR + s_) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  };
  if constexpr (REPI) {
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    float4* recv = r4 + WK * NI;     // [S][OWN]: slot = sender rank
    for (int idx = threadIdx.x; idx < NI; idx += WR * WK * 32) {
      float4 v = r4[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
      push4((uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN), rbar_s, idx / OWN, v);
    }
    if (rank < P) {
      for (int t = threadIdx.x; t < OWN; t += WR * WK * 32) {
        mbar_wait_cl(rbar_s, 0);
        float4 v = recv[t];
#pragma unroll
        for (int q = 1; q < S; q++) add4(v, recv[q * OWN + t]);
        store(rank * OWN + t, v);
      }
    }
    return;
  }
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WR * WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
    const int o = idx / OWN;
    if (S > 1 && rank != o) {
      const int sidx = rank < o ? rank : rank - 1;   // sender slot on the owner: 0 .. S - 2
      push4((uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN), rbar_s, o, v);
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) add4(v, r4[WK * NI + q * OWN + idx % OWN]);
    }
    store(idx, v);
  }
}
}  // namespace arz

// w = rrz units [16 / WR strip groups][CS][WK][WR][NU 1664 B] (pack_z13(.., WR)); base_hi / base_lo: the exponent >> 1 window bases; P = owners | OPT << 8
void rrz_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P, int64_t base_hi, int64_t base_lo, int64_t WR) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4h = (uint32_t)base_hi * 0x01010101u, b4l = (uint32_t)base_lo * 0x01010101u;
#define RRZW(mt, cs, wk, pp, opt, wr)                                                                                    \
  if (MT == mt && CS == cs && WK == wk && P == ((pp) | ((opt) << 8)) && WR == wr) {                                              \
    auto kf = arz::rrz<mt, cs, wk, pp, opt, wr>;                                                                         \
    constexpr int NI = wr * mt * 32;                                                                                      \
    const int smem = (wk * NI + (cs - (((opt) & 8) ? 0 : 1)) * (NI / pp)) * 16;                                     \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                        \
                 cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }        \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 / wr * cs)); lc.blockDim = dim3(wr * wk * 32); lc.dynamicSmemBytes = smem;                 \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K, b4h, b4l);                                                                  \
    if (e != cudaSuccess) { cudaGetLastError(); TORCH_CHECK(false, "rrz launch: ", cudaGetErrorString(e)); }        \
    return;                                                                                                          \
  }
#define RRZX(mt, cs, wk, pp, opt) RRZW(mt, cs, wk, pp, opt, 1)
  RRZ_LIST
  TORCH_CHECK(false, "rrz: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P);
}
