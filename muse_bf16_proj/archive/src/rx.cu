// rx: rd (register-direct 12-bit GEMV / skinny GEMM, src/rd.cu) with x resident in shared memory. The CTA's K slice of
// x (rb = ceil8(m) token rows per k-block, 128B swizzle) arrives by TMA at t = 0, issued before the weight loads so it
// is not queued behind them; the B fragments come from 2 conflict-free LDS.128 per token tile instead of L1-cached
// global loads. Units (rd stream order), escape records (RD_ER4, 16 per warp), decode (d9) and the reduction are rd's:
// CTA = WR strips x WK warps along K (warp = wk WR + wr), cluster of S CTAs along K with an owner-distributed sum, KU
// units per warp (compile time) with ST of them in flight in registers.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace rx {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 lds128(uint32_t a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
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
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
// never taken; ends the basic block so the loads above issue where written (ptxas cannot prove it)
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
  uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
  if ((t & (uint32_t)m) == 0x7fffffffu) never();
}

template <int MT, int ST, int WK, int S, int WR, int KU>
__global__ void __launch_bounds__(WR * WK * 32, 1) kern(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ w,
                                                       __nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
                                                       int m, int N, int rb, uint32_t base4, int ri) {
  constexpr int NW = WK * WR;                 // warps per CTA
  constexpr int NI = WR * MT * 32;            // float4 slots of one CTA's partial sums
  constexpr int OWN = NI / S;                 // slots owned by each cluster rank
  constexpr int KBc = KU * WK;                // k-blocks of this CTA
  static_assert(NI % S == 0, "owner split");
  static_assert(KU % ST == 0, "whole ST groups");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t xs = s2u(smem);
  const int xbytes = KBc * rb * 128;
  float4* r4 = (float4*)(smem + xbytes);      // [WK][NI] partials, then (S > 1) [S - 1][OWN] received
  uint64_t* bars = (uint64_t*)(smem + xbytes + (WK * NI + (S - 1) * OWN) * 16);
  const uint32_t xbar = s2u(&bars[0]), rbar = s2u(&bars[1]);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, cc = lane & 3;
  const int wk = warp / WR;
  const int strip = (blockIdx.x / S) * WR, rank = blockIdx.x % S;
  const int kb0 = rank * KBc, u0 = wk * KU;
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    mbar_init(xbar, 1);
    if (S > 1) { mbar_init(rbar, 1); mbar_expect_tx(rbar, (S - 1) * OWN * 16); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_tx(xbar, (uint32_t)xbytes);
    for (int j = 0; j < KBc; j++) tma_2d(xs + j * rb * 128, &xmap, (kb0 + j) * 64, 0, xbar);
  }
  // escape records of this warp: lane i < 16 holds record i (seq | lane << 8 | elem << 13 | hb << 18). ri: the 16 words
  // sit right after the warp's unit 0 in the stream (step 0 = [G][1536 + 64], then [KU - 1][G][1536]) and are loaded
  // with it: a separate record array is a scattered side read that DRAM serves late, and the unit-0 patch waits for it
  const size_t gw = (size_t)blockIdx.x * NW + warp, G = (size_t)gridDim.x * NW;
  auto uptr = [&](const int n) -> const uint8_t* {   // this lane's 16 B of unit n
    return (ri ? (n == 0 ? w + gw * 1600 : w + G * 1600 + ((size_t)(n - 1) * G + gw) * 1536) : w + ((size_t)n * G + gw) * 1536) + lane * 16;
  };
  uint32_t er = 0xFFFFFFFFu;
  if (!ri && lane < 16) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(esc + gw * 16 + lane));
  order_point(m);
  // units in stream order [KU][G][1536] (G = gridDim.x NW warps)
  uint4 wv[ST][3];
#pragma unroll
  for (int s = 0; s < ST; s++) {
    const uint8_t* p = uptr(s);
    wv[s][0] = ldw(p); wv[s][1] = ldw(p + 512); wv[s][2] = ldw(p + 1024);
    if (s == 0 && ri && lane < 16) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er) : "l"(w + gw * 1600 + 1536 + lane * 4));
  }
  order_point(m);
  __syncthreads();                            // the x barrier is initialized before anyone waits on it
  if (S > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[MT][4];
#pragma unroll
  for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  uint32_t rnext = __shfl_sync(0xffffffffu, er, 0);
  int eidx = 0;
  // B fragments: token row t = 8 i + g of k-block j holds its 16 B chunk c at chunk c ^ g (128B swizzle, t & 7 = g)
  const uint32_t xrow = xs + (uint32_t)(u0 * rb + g) * 128, ch0 = (uint32_t)((2 * cc) ^ g) << 4, ch1 = (uint32_t)((2 * cc + 1) ^ g) << 4;
  auto step = [&](const int s, const int n) {
    const uint32_t lg[4] = {wv[s][0].x, wv[s][0].y, wv[s][0].z, wv[s][0].w};
    const uint32_t lg8[4] = {wv[s][1].x, wv[s][1].y, wv[s][1].z, wv[s][1].w};
    const uint32_t cw[4] = {wv[s][2].x, wv[s][2].y, wv[s][2].z, wv[s][2].w};
    uint32_t a[16];
#pragma unroll
    for (int st = 0; st < 4; st++) {
      // d9 code bytes: bits 0-2 offset (row g), bit 7 its sign; bits 4-6 offset (row g + 8), its sign in bit 3 of the
      // next byte (cyclic): one 4-bit rotate lines both sign sets up at bit 7
      const uint32_t hg = (cw[st] & 0x87878787u) + base4;
      const uint32_t hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
      a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
      a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
      a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
      a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
    }
    if (n + ST < KU) {                        // the slot was decoded: refill it
      const uint8_t* p = uptr(n + ST);
      wv[s][0] = ldw(p); wv[s][1] = ldw(p + 512); wv[s][2] = ldw(p + 1024);
    }
    order_point(m);
    while ((rnext & 0xFFu) == (uint32_t)n) {  // escapes of this unit: the true high byte replaces the decoded one
      const uint32_t r0 = rnext;
      const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
      const uint32_t hbv = (r0 >> 18) & 0xFFu;
      if (lane == L) {
#pragma unroll
        for (int q2 = 0; q2 < 16; q2++)
          if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[q2] & 0xFFFF00FFu) | (hbv << 8));
      }
      eidx++;
      rnext = eidx < 16 ? __shfl_sync(0xffffffffu, er, eidx & 31) : 0xFFFFFFFFu;
    }
    if (n == 0) mbar_wait(xbar, 0);
    const uint32_t xb = xrow + (uint32_t)(n * rb) * 128;
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const uint4 x0 = lds128(xb + i * 1024 + ch0), x1 = lds128(xb + i * 1024 + ch1);
      const uint32_t b[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
      for (int st = 0; st < 4; st++) mma16816(acc[i], a + 4 * st, b[2 * st], b[2 * st + 1]);
    }
  };
#pragma unroll 1
  for (int n0 = 0; n0 < KU; n0 += ST) {
#pragma unroll
    for (int s = 0; s < ST; s++) step(s, n0 + s);
  }
  // reduce: r4[warp][i][lane] = r4[wk NI + (wr MT + i) 32 + lane]
#pragma unroll
  for (int i = 0; i < MT; i++) r4[warp * (MT * 32) + i * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
  if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  __syncthreads();
  for (int idx = tid; idx < NI; idx += NW * 32) {
    float4 v = r4[idx];
#pragma unroll
    for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    if constexpr (S > 1) {
      const int o = idx / OWN;
      if (rank != o) {
        uint32_t dst, bar;
        const uint32_t loc = s2u(r4 + WK * NI + (rank < o ? rank : rank - 1) * OWN + idx % OWN);
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar), "r"(o));
        asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                     :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
        continue;
      }
      mbar_wait_cl(rbar, 0);
#pragma unroll
      for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
    }
    // idx = (strip-in-CTA r, n-tile i, lane)
    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
  }
  // no closing cluster barrier: an owner's receive barrier completes only after every push into it has landed
}
}  // namespace rx

static PFN_cuTensorMapEncodeTiled_v12000 rx_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

#ifndef RX_LIST   // (MT, ST, WK, CS, WR, KU): o m=8/16/32 (KB 16), unpooler m=16/32 (KB 64, cluster 2), pooler m=16 (KB 128, cluster 2)
#define RX_LIST(X) \
  X(1, 1, 8, 1, 4, 2) X(1, 1, 4, 1, 4, 4) X(2, 1, 8, 1, 4, 2) X(2, 2, 4, 1, 4, 4) X(4, 1, 4, 1, 4, 4) X(4, 2, 4, 1, 4, 4) \
  X(2, 2, 2, 2, 8, 16) X(4, 2, 2, 2, 8, 16) X(2, 2, 4, 2, 4, 16)
#endif

// units / esc: rd's (rd_run with RD_ER4, RD_ESR=16; units [KU][G][1536] in stream order, G = strips / WR * CS * WK * WR)
void rx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t WR_) {
  const int ri = (int)((WR_ >> 8) & 1);       // bit 8 of WR: inline records (w = the step-0 [G][1536 + 64] stream)
  const int64_t WR = WR_ & 255;
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  const int strips = N / 16, rb = (m + 7) / 8 * 8;
  TORCH_CHECK(rb <= 8 * MT && KB % (CS * WK) == 0 && strips % WR == 0, "rx: shape");
  const int KU = (int)(KB / (CS * WK));
  CUtensorMap xmap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = rx_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "rx: x tensor map failed ", (int)r);
  }
  const uint8_t* wp = (const uint8_t*)w.data_ptr();
  __nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
  const uint32_t* ep = (const uint32_t*)esc.data_ptr();
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
  auto st = at::cuda::getCurrentCUDAStream();
#define RXL(mt, stg, wk, cs, wr, ku)                                                                                 \
  if (MT == mt && ST == stg && WK == wk && CS == cs && WR == wr && KU == ku) {                                       \
    auto kf = rx::kern<mt, stg, wk, cs, wr, ku>;                                                                     \
    const int smem = 1024 + ku * wk * rb * 128 + (wk * wr * mt * 32 + (cs - 1) * (wr * mt * 32 / cs)) * 16 + 16;    \
    TORCH_CHECK(smem <= 232448, "rx: shared memory");                                                                \
    cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);                                     \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(strips / wr * cs)); lc.blockDim = dim3(wr * wk * 32); lc.dynamicSmemBytes = smem;   \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = cs > 1 ? 1 : 0;                                                                     \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, xmap, wp, op, ep, m, N, rb, b4, ri);                                     \
    TORCH_CHECK(e == cudaSuccess, "rx launch: ", cudaGetErrorString(e));                                             \
    return;                                                                                                          \
  }
  RX_LIST(RXL)
  TORCH_CHECK(false, "rx: no instantiation MT=", MT, " ST=", ST, " WK=", WK, " CS=", CS, " WR=", WR, " KU=", KU);
}
