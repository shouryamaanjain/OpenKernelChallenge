// agent_router rr2: the router at m <= 32 as rd::rrt (register-direct uncompressed BF16 hi / lo units, one-shot loads,
// cluster K split with owner-distributed DSMEM sum), but each warp covers RT strips (16 RT rows) of its k-blocks, so
// one x fragment feeds RT strips: x L2->SM traffic is 1 / RT of rrt's at the same per-warp weight bytes.
// Units: w = [CTA = strip group * S + rank][warp][NU = KU RT 2][2048] plane-major (quad q of every lane is one
// contiguous 512 B plane); unit n = (j RT + r) 2 + h: k-block j of the warp, strip r of the group, h = 0 hi / 1 lo.
// OPT: 1 no order point after the loads; 8 public-style epilogue (every rank pushes its part to the owner, owners add
// S parts); 16 hi and lo into one accumulator chain (fewer registers; default: separate chains when RT MT <= 4).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace ar2 {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
DEV uint4 ldx(const void* p) {
  uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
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

template <int MT, int RT, int S, int WK, int P, int OPT>
__global__ void __launch_bounds__(WK * 32) rr2(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               float* __restrict__ out, int m, int N, int K) {
  constexpr int KU = 128 / S / WK;     // k-blocks per warp
  constexpr int NU = 2 * KU * RT;      // units per warp
  constexpr int NI = RT * MT * 32;     // float4 outputs of a CTA
  constexpr int OWN = NI / P;
  static_assert(NI % P == 0 && P <= S && KU * S * WK == 128, "shape");
  constexpr bool NOOP = OPT & 1, REPI = (OPT & 8) && S > 1;
  constexpr bool AB_NOX = OPT & 32, AB_NOMMA = OPT & 64;   // probe ablations (wrong results)
  constexpr bool SEP = !(OPT & 16) && RT * MT <= 4;
  constexpr int NH = SEP ? 2 : 1;
  extern __shared__ __align__(16) float red[];   // [WK][NI] float4 partials, then [S - 1 (REPI: S)][OWN] float4 received
  __shared__ __align__(8) uint64_t rbar;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
  const int grp = blockIdx.x / S, rank = blockIdx.x % S;
  const int kbs = (rank * WK + warp) * KU;
  const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
  const uint8_t* wl = w + ((size_t)(blockIdx.x * WK + warp) * NU) * 2048 + lane * 16;
  uint4 wv[NU][4];
  uint4 xv[KU][MT][2];
#pragma unroll
  for (int n = 0; n < NU; n++) {
    const uint8_t* p = wl + n * 2048;
    wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024); wv[n][3] = ldw(p + 1536);
  }
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
      if constexpr (AB_NOX) { xv[j][i][0] = make_uint4(lane, j, i, 1); xv[j][i][1] = make_uint4(i, lane, j, 2); }
      else { xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8); }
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
  float acc[RT][NH][MT][4];
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int h = 0; h < NH; h++)
#pragma unroll
      for (int i = 0; i < MT; i++) acc[r][h][i][0] = acc[r][h][i][1] = acc[r][h][i][2] = acc[r][h][i][3] = 0.f;
#pragma unroll
  for (int j = 0; j < KU; j++)
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        const int n = (j * RT + r) * 2 + h;
        const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,
                                wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};
#pragma unroll
        for (int st = 0; st < 4; st++)
#pragma unroll
          for (int i = 0; i < MT; i++) {
            const uint4 x0 = xv[j][i][0], x1 = xv[j][i][1];
            const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            if constexpr (AB_NOMMA) {
              float* d = acc[r][SEP ? h : 0][i];
              d[st] = __int_as_float(__float_as_int(d[st]) ^ a[4 * st] ^ a[4 * st + 1] ^ a[4 * st + 2] ^ a[4 * st + 3] ^ xb[2 * st] ^ xb[2 * st + 1]);
            } else {
              mma16816(acc[r][SEP ? h : 0][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
            }
          }
      }
  float4* r4 = (float4*)red;
#pragma unroll
  for (int r = 0; r < RT; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) {
      float4 v = make_float4(acc[r][0][i][0], acc[r][0][i][1], acc[r][0][i][2], acc[r][0][i][3]);
      if constexpr (SEP) add4(v, make_float4(acc[r][1][i][0], acc[r][1][i][1], acc[r][1][i][2], acc[r][1][i][3]));
      r4[warp * NI + (r * MT + i) * 32 + lane] = v;
    }
  auto store = [&](int idx, float4 v) {
    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT;
    const int tok = 8 * i + 2 * (ln & 3), row = (grp * RT + r) * 16 + (ln >> 2);
    if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
    if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
  };
  if constexpr (REPI) {
    __syncthreads();
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    float4* recv = r4 + WK * NI;     // [S][OWN]: slot = sender rank
    for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
      float4 v = r4[idx];
#pragma unroll
      for (int q = 1; q < WK; q++) add4(v, r4[q * NI + idx]);
      push4((uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN), rbar_s, idx / OWN, v);
    }
    if (rank < P) {
      for (int t = threadIdx.x; t < OWN; t += WK * 32) {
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
  for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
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
}  // namespace ar2

// w = rr2 units (see above); P = owners | OPT << 8
void rr2_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t RT, int64_t CS, int64_t WK, int64_t P) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  auto st = at::cuda::getCurrentCUDAStream();
#define RR2X(mt, rt, cs, wk, pp, opt)                                                                                \
  if (MT == mt && RT == rt && CS == cs && WK == wk && P == ((pp) | ((opt) << 8))) {                                  \
    auto kf = ar2::rr2<mt, rt, cs, wk, pp, opt>;                                                                     \
    constexpr int NI = rt * mt * 32;                                                                                 \
    const int smem = (wk * NI + (cs - (((opt) & 8) ? 0 : 1)) * (NI / pp)) * 16;                                     \
    static bool init = false;                                                                                        \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);                        \
                 cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); init = true; }        \
    cudaLaunchConfig_t lc = {};                                                                                      \
    lc.gridDim = dim3((unsigned)(16 / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem;            \
    lc.stream = st;                                                                                                  \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
    at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
    lc.attrs = at; lc.numAttrs = 1;                                                                                  \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(),    \
        (float*)out.data_ptr(), m, N, K);                                                                            \
    if (e != cudaSuccess) { cudaGetLastError(); TORCH_CHECK(false, "rr2 launch: ", cudaGetErrorString(e)); }                                            \
    return;                                                                                                          \
  }
  RR2_LIST
  TORCH_CHECK(false, "rr2: no instantiation MT=", MT, " RT=", RT, " CS=", CS, " WK=", WK, " P=", P);
}
