// qkv-gap decomposition toy (timing only, random 12-bit-sized units): rd-like m=1 GEMV, 16-row strips, 1536 B units
// (step-major over all CTAs of the grid), d9-style decode + mma.sync. MODE: 0 static, 1 stream (loads only),
// 2 next-early (copy, issue next, process), 3 no mma (decode kept alive), 4 no decode (mma on raw words),
// 5 no x loads. KS: K split over KS CTAs per strip (grid KS x strips; no cross-CTA sum: timing only).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace tq5 {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV uint4 ldx(const void* p) { uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) { uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t)); if ((t & (uint32_t)m) == 0x7fffffffu) never(); }
struct Unit { uint4 w0, w1, w2, xa, xb; };
template <int MODE>
DEV void load_unit(Unit& u, const uint8_t* w, const __nv_bfloat16* x, int unit, int sidx, int nstream, int lane) {
  const uint8_t* p = w + ((size_t)unit * nstream + sidx) * 1536 + lane * 16;
  u.w0 = ldw(p); u.w1 = ldw(p + 512); u.w2 = ldw(p + 1024);
  if constexpr (MODE != 5) { const __nv_bfloat16* q = x + unit * 64 + (lane & 3) * 16; u.xa = ldx(q); u.xb = ldx(q + 8); }
  else { u.xa = make_uint4(0x3f803f80u, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u); u.xb = u.xa; }
}
template <int MODE>
DEV void proc_unit(const Unit& u, float* acc, int lane) {
  const uint32_t L[8] = {u.w0.x, u.w0.y, u.w0.z, u.w0.w, u.w1.x, u.w1.y, u.w1.z, u.w1.w};
  const uint32_t N[4] = {u.w2.x, u.w2.y, u.w2.z, u.w2.w};
  const uint32_t B = 0x38383838u;
  const bool tok0 = (lane >> 2) == 0;
  const uint32_t xw[8] = {u.xa.x, u.xa.y, u.xa.z, u.xa.w, u.xb.x, u.xb.y, u.xb.z, u.xb.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    uint32_t a[4];
    if constexpr (MODE == 4) { a[0] = L[2 * s]; a[1] = N[s]; a[2] = L[2 * s + 1]; a[3] = N[s] ^ L[2 * s]; }
    else {
      const uint32_t X = N[s];
      const uint32_t HG = (X & 0x87878787u) + B;
      const uint32_t HG8 = (__funnelshift_r(X, X, 4) & 0x87878787u) + B;
      a[0] = prmt(L[2 * s], HG, 0x5140); a[1] = prmt(L[2 * s], HG8, 0x7362);
      a[2] = prmt(L[2 * s + 1], HG, 0x7362); a[3] = prmt(L[2 * s + 1], HG8, 0x5140);
    }
    const uint32_t b0 = tok0 ? xw[2 * s] : 0u, b1 = tok0 ? xw[2 * s + 1] : 0u;
    if constexpr (MODE == 3) { acc[0] = __int_as_float(__float_as_int(acc[0]) ^ (int)((a[0] ^ a[1] ^ a[2] ^ a[3] ^ b0 ^ b1) & 0x0F0F0F0Fu)); }
    else mma16816(acc, a, b0, b1);
  }
}
template <int NW, int ST, int MODE, int KS>
__global__ void __launch_bounds__(NW * 32) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ out, int nstrip, int NU, int m, const uint32_t* __restrict__ esc) {
  __shared__ float red[NW][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int strip = blockIdx.x / KS, ks = blockIdx.x % KS;
  const int nstream = nstrip * KS * NW;                 // unit streams: (strip, ks, warp)
  const int sidx = blockIdx.x * NW + warp;
  const int KU = NU / KS / NW;                          // units per warp
  const int kb0 = ks * (NU / KS) + warp * KU;           // first k-block of this warp
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  Unit q[ST];
#pragma unroll
  for (int i = 0; i < ST; i++) if (i < KU) load_unit<MODE>(q[i], w, x + (size_t)kb0 * 64 - 0, i, sidx, nstream, lane);
  order_point(m);
  if constexpr (MODE == 2) {
    for (int j = 0; j < KU; j++) {
      Unit cp = q[0];
      asm volatile("" :: "r"(cp.w0.x), "r"(cp.w0.y), "r"(cp.w0.z), "r"(cp.w0.w), "r"(cp.w1.x), "r"(cp.w1.y), "r"(cp.w1.z), "r"(cp.w1.w),
                   "r"(cp.w2.x), "r"(cp.w2.y), "r"(cp.w2.z), "r"(cp.w2.w), "r"(cp.xa.x), "r"(cp.xb.x) : "memory");
      if (j + 1 < KU) load_unit<MODE>(q[0], w, x + (size_t)kb0 * 64, j + 1, sidx, nstream, lane);
      order_point(m);
      proc_unit<MODE>(cp, acc, lane);
    }
  } else {
    for (int j = 0; j < KU; j += ST) {
#pragma unroll
      for (int i = 0; i < ST; i++) {
        if (j + i < KU) {
          if constexpr (MODE == 1) acc[0] += __int_as_float((int)(q[i].w0.x ^ q[i].w1.y ^ q[i].w2.z ^ q[i].xa.x) & 0x0F0F0F0F);
          else proc_unit<MODE>(q[i], acc, lane);
          if (j + i + ST < KU) load_unit<MODE>(q[i], w, x + (size_t)kb0 * 64, j + i + ST, sidx, nstream, lane);
          order_point(m);
        }
      }
    }
  }
  if constexpr (MODE == 7) {
    // VE-like pass: the warp's record word (loaded with unit 0's step region), 2 x gathers, one correction mma
    const uint32_t rw = esc[(size_t)(blockIdx.x * NW + warp) * 32 + lane];
    const uint32_t r0 = __shfl_sync(0xffffffffu, rw, 0), r1 = __shfl_sync(0xffffffffu, rw, 1);
    if (r0 != 0xFFFFFFFFu) {
      unsigned short xa = 0, xb = 0;
      if ((lane >> 2) == 0) {
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(x + (size_t)kb0 * 64 + (r0 & 1023u)));
        asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(x + (size_t)kb0 * 64 + (r1 & 1023u)));
      }
      uint32_t A[4] = {(lane == (int)(r0 >> 27)) ? r0 : 0u, 0u, (lane == (int)(r1 >> 27)) ? r1 : 0u, 0u};
      mma16816(acc, A, (uint32_t)xa | ((uint32_t)xa << 16), (uint32_t)xb | ((uint32_t)xb << 16));
    }
  }
#pragma unroll
  for (int e = 0; e < 4; e++) red[warp][lane][e] = acc[e];
  __syncthreads();
  if constexpr (MODE == 9) {
    // cluster-free pair sum: rank 1 publishes its CTA partial (512 B) + a flag; rank 0 waits, adds, stores, resets
    float* scratch = (float*)(esc + 4194304) + (size_t)strip * 128;
    int* flag = (int*)(esc + 4194304 + 2097152) + strip;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (threadIdx.x < 32) {
      for (int i = 0; i < NW; i++) for (int e = 0; e < 4; e++) v[e] += red[i][threadIdx.x][e];
      if (ks == 1) {
        *(float4*)(scratch + threadIdx.x * 4) = make_float4(v[0], v[1], v[2], v[3]);
        __threadfence();
        __syncwarp();
        if (threadIdx.x == 0) atomicExch(flag, 1);
      } else {
        if (threadIdx.x == 0) { while (atomicAdd(flag, 0) == 0) { } }
        __syncwarp();
        __threadfence();
        const float4 u = __ldcg((const float4*)(scratch + threadIdx.x * 4));
        v[0] += u.x; v[1] += u.y; v[2] += u.z; v[3] += u.w;
        const int g = threadIdx.x >> 2, c = threadIdx.x & 3;
        if (c == 0) { out[strip * 16 + g] = __float2bfloat16(v[0]); out[strip * 16 + g + 8] = __float2bfloat16(v[2]); }
        if (threadIdx.x == 0) *flag = 0;
      }
    }
    return;
  }
  if constexpr (MODE >= 6 && MODE != 8) {
    __shared__ float recv[32][4];
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (threadIdx.x < 32) {
      for (int i = 0; i < NW; i++) for (int e = 0; e < 4; e++) v[e] += red[i][threadIdx.x][e];
      if (ks == 1) {   // push the CTA partial into rank 0's receive slots
        uint32_t loc = (uint32_t)__cvta_generic_to_shared(&recv[threadIdx.x][0]), dst;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
        asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dst), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
      }
    }
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    if (threadIdx.x < 32) {
      if (ks == 0) {
        const int g = threadIdx.x >> 2, c = threadIdx.x & 3;
        for (int e = 0; e < 4; e++) v[e] += recv[threadIdx.x][e];
        if (c == 0) { out[strip * 16 + g] = __float2bfloat16(v[0]); out[strip * 16 + g + 8] = __float2bfloat16(v[2]); }
      }
    }
    return;
  }
  if (threadIdx.x < 32) {
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < NW; i++) for (int e = 0; e < 4; e++) v[e] += red[i][threadIdx.x][e];
    const int g = threadIdx.x >> 2, c = threadIdx.x & 3;
    if (c == 0 && ks == 0) { out[strip * 16 + g] = __float2bfloat16(v[0]); out[strip * 16 + g + 8] = __float2bfloat16(v[2]); }
  }
}
}  // namespace tq5

void tq5_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t NW, int64_t ST, int64_t MODE, int64_t KS) {
  const int nstrip = out.size(0) / 16, NU = x.size(0) / 64;
  auto st = at::cuda::getCurrentCUDAStream();
#define L(nw, s, md, ks) if (NW == nw && ST == s && MODE == md && KS == ks) { \
    auto kf = tq5::kern<nw, s, md, ks>; \
    cudaLaunchConfig_t lc = {}; lc.gridDim = dim3((unsigned)(nstrip * ks)); lc.blockDim = dim3(nw * 32); lc.stream = st; \
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; \
    at[0].val.clusterDim.x = ks; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; \
    lc.attrs = at; lc.numAttrs = (md >= 6 && md != 9) ? 1 : 0; \
    cudaError_t e = cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), nstrip, NU, 1, (const uint32_t*)esc.data_ptr()); \
    TORCH_CHECK(e == cudaSuccess, cudaGetErrorString(e)); return; }
  L(16, 1, 0, 1) L(16, 1, 1, 1) L(16, 1, 0, 2) L(16, 1, 1, 2) L(16, 1, 6, 2) L(16, 1, 8, 2) L(16, 1, 9, 2) L(8, 1, 0, 2) L(8, 1, 8, 2) L(8, 1, 9, 2)
#undef L
  TORCH_CHECK(false, "tq5: no instantiation");
}
