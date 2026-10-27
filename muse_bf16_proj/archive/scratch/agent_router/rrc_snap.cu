// rrc: the router (FP32 W as BF16 hi + lo, FP32 accumulation) at m <= 32 on 12-bit compressed hi / lo units: rrt's
// grid (16 strips x a cluster of S ranks along K, WK warps per CTA, every warp loads its KU k-blocks of hi and lo once,
// up front), with 1536 B units (low-byte planes + d9 code plane, 25% fewer bytes than BF16 units) decoded in registers
// (separate exponent bases for hi and lo) and the rare escapes patched from 4-byte per-warp records. The cluster sum
// goes to P owner ranks (rank o owns outputs [o OWN, (o + 1) OWN)).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

#ifndef RRC_ESR
#define RRC_ESR 16      // escape-record slots per warp
#endif

namespace rrc {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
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

// w: [16 S][WK][NU][1536] (unit 2 j = hi, 2 j + 1 = lo of the warp's k-block j); esc: [16 S WK][RRC_ESR] records
// (n | lane << 8 | elem << 13 | true high byte << 18, sorted by n; 0xFFFFFFFF = none)
template <int MT, int S, int WK, int P>
__global__ void __launch_bounds__(WK * 32) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                float* __restrict__ out, const uint32_t* __restrict__ esc, int m, int N,
                                                int K, uint32_t b4h, uint32_t b4l) {
  constexpr int KU = 128 / S / WK;
  constexpr int NU = 2 * KU;
  constexpr int NI = MT * 32;          // float4 outputs of a strip
  constexpr int OWN = NI / P;          // float4 outputs per owner rank
  static_assert(NI % P == 0 && P <= S && KU >= 1, "rrc shape");
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int strip = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  uint32_t er = 0xFFFFFFFFu;
#ifdef RRC_EMB
  // records embedded right after the warp's units (same DRAM rows as the units, not a separate array)
  constexpr int WBLK = NU * 1536 + RRC_ESR * 4;
  if (lane < RRC_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er)
      : "l"((const uint32_t*)(w + (size_t)(blockIdx.x * WK + warp) * WBLK + NU * 1536) + lane));
#elif !defined(RRC_NOESC)
  if (lane < RRC_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(esc + ((size_t)blockIdx.x * WK + warp) * RRC_ESR + lane));
  order_point(m);   // the record load goes out before the unit burst
#endif
#ifdef RRC_EMB
  const uint8_t* wl = w + (size_t)(blockIdx.x * WK + warp) * (NU * 1536 + RRC_ESR * 4) + lane * 16;
#else
  const uint8_t* wl = w + ((size_t)(blockIdx.x * WK + warp) * NU) * 1536 + lane * 16;
#endif
  uint4 wv[NU][3];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + n * 1536;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
    }
  order_point(m);
  if (S > 1) {
    if (rank < P && threadIdx.x == 0) {
      mbar_init(rbar_s, 1);
      mbar_expect_tx(rbar_s, (S - 1) * OWN * 16);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  float acc[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; h++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er, 0);
  int eidx = 0;
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint32_t b4 = (n & 1) ? b4l : b4h;
    const uint32_t lg[4] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w};
    const uint32_t lg8[4] = {wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w};
    const uint32_t cw[4] = {wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w};
    uint32_t a[16];
#ifdef RRC_NODEC
#pragma unroll
    for (int st = 0; st < 4; st++) { a[4 * st] = lg[st]; a[4 * st + 1] = lg8[st]; a[4 * st + 2] = cw[st]; a[4 * st + 3] = lg[st] ^ cw[st] ^ b4; }
#else
#pragma unroll
    for (int st = 0; st < 4; st++) {
      const uint32_t hg = (cw[st] & 0x87878787u) + b4;
      const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + b4;
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
#endif
#if defined(RRC_NOLOOP) || defined(RRC_POST) || defined(RRC_POST2)
    if (n == NU - 1) asm volatile("" :: "r"(rnext));
    while (false) {
#else
    while ((rnext & 0xFFu) == (uint32_t)n) {     // escapes of unit n: the unit holds the true low byte
#endif
      const uint32_t r0 = rnext, hbv = (r0 >> 18) & 0xFFu;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[q2] & 0xFFFF00FFu) | (hbv << 8));
      }
      eidx++;
      rnext = eidx < RRC_ESR ? __shfl_sync(0xffffffffu, er, eidx & 31) : 0xFFFFFFFFu;
    }
#pragma unroll
    for (int st = 0; st < 4; st++)
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
        const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        mma16816(acc[n & 1][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
      }
  }
#ifdef RRC_POST
  // escapes after the main loop, so no MMA waits for the records (a small per-warp load that lands behind the whole
  // grid's one-shot weight burst): per record, one-element A fragments add +true and -decoded for that weight with
  // two MMAs on the x fragments already in registers (both exact bf16 values, exact fp32 products)
#pragma unroll 1
  for (int ei = 0; ei < RRC_ESR; ei++) {
    const uint32_t rec = __shfl_sync(0xffffffffu, er, ei);
    if (rec == 0xFFFFFFFFu) break;
    const int n = rec & 0xFF, L = (rec >> 8) & 31, el = (rec >> 13) & 31;
    const uint32_t hbv = (rec >> 18) & 0xFFu;
    const int q = el >> 1, st = q >> 2, jj = q & 3, hh = el & 1;
    uint32_t tw = 0, ww = 0;
    if (lane == L) {
      uint4 p0 = wv[0][0], p1 = wv[0][1], p2 = wv[0][2];
#pragma unroll
      for (int u = 1; u < NU; u++) if (n == u) { p0 = wv[u][0]; p1 = wv[u][1]; p2 = wv[u][2]; }
      const uint32_t b4 = (n & 1) ? b4l : b4h;
      uint32_t lgw = p0.x, lg8w = p1.x, cww = p2.x;
      if (st == 1) { lgw = p0.y; lg8w = p1.y; cww = p2.y; }
      if (st == 2) { lgw = p0.z; lg8w = p1.z; cww = p2.z; }
      if (st == 3) { lgw = p0.w; lg8w = p1.w; cww = p2.w; }
      const uint32_t hg = (cww & 0x87878787u) + b4;
      const uint32_t hg8 = (__funnelshift_r(cww, cww, 4) & 0x87878787u) + b4;
      uint32_t reg = prmt(lgw, hg, 0x5140);
      if (jj == 1) reg = prmt(lg8w, hg8, 0x5140);
      if (jj == 2) reg = prmt(lgw, hg, 0x7362);
      if (jj == 3) reg = prmt(lg8w, hg8, 0x7362);
      ww = hh ? (reg >> 16) : (reg & 0xFFFFu);
      tw = (ww & 0x00FFu) | (hbv << 8);
    }
    const uint32_t tv = hh ? (tw << 16) : tw, nv = hh ? ((ww ^ 0x8000u) << 16) : (ww ^ 0x8000u);
    uint32_t at[4] = {0u, 0u, 0u, 0u}, aw[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int j = 0; j < 4; j++) if (lane == L && j == jj) { at[j] = tv; aw[j] = nv; }
#pragma unroll
    for (int i = 0; i < MT; i++) {
      uint4 x0 = xv[0][i][0], x1 = xv[0][i][1];
#pragma unroll
      for (int u = 1; u < KU; u++) if ((n >> 1) == u) { x0 = xv[u][i][0]; x1 = xv[u][i][1]; }
      uint32_t b0 = x0.x, b1 = x0.y;
      if (st == 1) { b0 = x0.z; b1 = x0.w; }
      if (st == 2) { b0 = x1.x; b1 = x1.y; }
      if (st == 3) { b0 = x1.z; b1 = x1.w; }
      mma16816(acc[0][i], at, b0, b1);
      mma16816(acc[0][i], aw, b0, b1);
    }
  }
#endif
  float4* r4 = (float4*)red;
#pragma unroll
  for (int i = 0; i < MT; i++)
    r4[(warp * MT + i) * 32 + lane] = make_float4(acc[0][i][0] + acc[1][i][0], acc[0][i][1] + acc[1][i][1],
                                                  acc[0][i][2] + acc[1][i][2], acc[0][i][3] + acc[1][i][3]);
#ifdef RRC_POST2
  // escapes after the main loop, into this warp's partials in shared memory: lane L (owner of the escaped weight in
  // the A fragment) broadcasts delta = true - decoded (exact in FP32), and the 8 lanes holding that k column of x in
  // their B fragments (lanes g * 4 + cc_L) add delta * x[token][k] at (row, token) of the C fragment layout
  __syncwarp();
#pragma unroll 1
  for (int ei = 0; ei < RRC_ESR; ei++) {
    const uint32_t rec = __shfl_sync(0xffffffffu, er, ei);
    if (rec == 0xFFFFFFFFu) break;
    const int n = rec & 0xFF, L = (rec >> 8) & 31, el = (rec >> 13) & 31;
    const int q = el >> 1, st = q >> 2, jj = q & 3, hh = el & 1;
    float dl = 0.f;
    if (lane == L) {
      uint4 p0 = wv[0][0], p1 = wv[0][1], p2 = wv[0][2];
#pragma unroll
      for (int u = 1; u < NU; u++) if (n == u) { p0 = wv[u][0]; p1 = wv[u][1]; p2 = wv[u][2]; }
      const uint32_t b4 = (n & 1) ? b4l : b4h;
      uint32_t lgw = p0.x, lg8w = p1.x, cww = p2.x;
      if (st == 1) { lgw = p0.y; lg8w = p1.y; cww = p2.y; }
      if (st == 2) { lgw = p0.z; lg8w = p1.z; cww = p2.z; }
      if (st == 3) { lgw = p0.w; lg8w = p1.w; cww = p2.w; }
      const uint32_t hg = (cww & 0x87878787u) + b4;
      const uint32_t hg8 = (__funnelshift_r(cww, cww, 4) & 0x87878787u) + b4;
      uint32_t reg = prmt(lgw, hg, 0x5140);
      if (jj == 1) reg = prmt(lg8w, hg8, 0x5140);
      if (jj == 2) reg = prmt(lgw, hg, 0x7362);
      if (jj == 3) reg = prmt(lg8w, hg8, 0x7362);
      const uint32_t ww = hh ? (reg >> 16) : (reg & 0xFFFFu);
      const uint32_t tw = (ww & 0x00FFu) | (((rec >> 18) & 0xFFu) << 8);
      dl = __uint_as_float(tw << 16) - __uint_as_float(ww << 16);
    }
    dl = __shfl_sync(0xffffffffu, dl, L);
    if ((lane & 3) == (L & 3)) {
      const int gs = lane >> 2, wsel = 2 * st + (jj >> 1);
      float* rb = (float*)red;
#pragma unroll
      for (int i = 0; i < MT; i++) {
        uint4 x0 = xv[0][i][0], x1 = xv[0][i][1];
#pragma unroll
        for (int u = 1; u < KU; u++) if ((n >> 1) == u) { x0 = xv[u][i][0]; x1 = xv[u][i][1]; }
        uint32_t xw = x0.x;
        if (wsel == 1) xw = x0.y;
        if (wsel == 2) xw = x0.z;
        if (wsel == 3) xw = x0.w;
        if (wsel == 4) xw = x1.x;
        if (wsel == 5) xw = x1.y;
        if (wsel == 6) xw = x1.z;
        if (wsel == 7) xw = x1.w;
        const float xval = __uint_as_float(hh ? (xw & 0xFFFF0000u) : (xw << 16));
        atomicAdd(rb + ((warp * MT + i) * 32 + (L >> 2) * 4 + (gs >> 1)) * 4 + (jj & 1) * 2 + (gs & 1), dl * xval);
      }
    }
  }
#endif
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    const int o = idx / OWN;
    if (S > 1 && rank != o) {
      const int sidx = rank < o ? rank : rank - 1;   // sender slot on the owner: 0 .. S - 2
      uint32_t dst, bar;
      const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN);
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                   :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
      continue;
    }
    if (S > 1) {
      mbar_wait_cl(rbar_s, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  }
}
}  // namespace rrc

// w: [16 CS][WK][2 KU][1536] compressed hi / lo units; esc: [16 CS WK][RRC_ESR] int32; out FP32 [m][256]
void rrc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t base_hi, int64_t base_lo,
             int64_t MT, int64_t CS, int64_t WK, int64_t P) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
  const uint32_t b4h = (uint32_t)base_hi * 0x01010101u, b4l = (uint32_t)base_lo * 0x01010101u;
#define RRCL(mt, cs, wk, pp)                                                                                         \
  if (MT == mt && CS == cs && WK == wk && P == pp) {                                                                 \
    auto kf = rrc::kern<mt, cs, wk, pp>;                                                                             \
    const int smem = (wk * mt * 32 + (cs - 1) * (mt * 32 / pp)) * 16;                                                \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }         \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = cs > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), (const uint32_t*)esc.data_ptr(), m, N, K, b4h, b4l);                                 \
    TORCH_CHECK(e == cudaSuccess, "rrc launch: ", cudaGetErrorString(e));                                            \
    return;                                                                                                          \
  }
  RRCL(1, 16, 8, 4) RRCL(1, 16, 8, 1) RRCL(1, 16, 8, 8) RRCL(2, 16, 8, 4) RRCL(2, 16, 8, 1) RRCL(4, 16, 4, 4)
  RRCL(1, 16, 4, 4) RRCL(2, 16, 4, 4) RRCL(4, 16, 8, 4) RRCL(1, 8, 8, 4) RRCL(2, 8, 8, 4)
  TORCH_CHECK(false, "rrc: no instantiation MT=", MT, " CS=", CS, " WK=", WK, " P=", P);
}
