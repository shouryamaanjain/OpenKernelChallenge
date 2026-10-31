// A/B: rd-like m=1 GEMV stream (16-row strips, 1536 B units = 16 rows x 64 k of 12-bit weights, d9-style decode,
// mma.sync m16n8k16) with static per-warp K ranges vs dynamic intra-CTA unit claiming (smem counter). Timing only:
// the weight bytes are random, the result is meaningless.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace dyn {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV uint4 ldx(const void* p) { uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
struct Unit { uint4 w0, w1, w2; uint4 xa, xb; };
DEV void load_unit(Unit& u, const uint8_t* w, const __nv_bfloat16* x, int unit, int strip, int nstrip, int lane) {
  const uint8_t* p = w + ((size_t)unit * nstrip + strip) * 1536 + lane * 16;   // step-major: unit-major over strips
  u.w0 = ldw(p); u.w1 = ldw(p + 512); u.w2 = ldw(p + 1024);
  const __nv_bfloat16* q = x + unit * 64 + (lane & 3) * 16;                      // token 0 only (m = 1)
  u.xa = ldx(q); u.xb = ldx(q + 8);
}
DEV void proc_unit(const Unit& u, float* acc, int lane) {
  const uint32_t L[8] = {u.w0.x, u.w0.y, u.w0.z, u.w0.w, u.w1.x, u.w1.y, u.w1.z, u.w1.w};
  const uint32_t N[4] = {u.w2.x, u.w2.y, u.w2.z, u.w2.w};
  const uint32_t B = 0x38383838u;
  const bool tok0 = (lane >> 2) == 0;
  const uint32_t xw[8] = {u.xa.x, u.xa.y, u.xa.z, u.xa.w, u.xb.x, u.xb.y, u.xb.z, u.xb.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t X = N[s];
    const uint32_t HG = (X & 0x87878787u) + B;
    const uint32_t HG8 = (__funnelshift_r(X, X, 4) & 0x87878787u) + B;
    uint32_t a[4];
    a[0] = prmt(L[2 * s], HG, 0x5140); a[1] = prmt(L[2 * s], HG8, 0x7362);
    a[2] = prmt(L[2 * s + 1], HG, 0x7362); a[3] = prmt(L[2 * s + 1], HG8, 0x5140);
    const uint32_t b0 = tok0 ? xw[2 * s] : 0u, b1 = tok0 ? xw[2 * s + 1] : 0u;
    mma16816(acc, a, b0, b1);
  }
}
// MODE 0 static: warp w owns units [w KU, (w + 1) KU); MODE 1 dynamic: smem counter, ST units in flight per warp
template <int NW, int ST, int MODE>
__global__ void __launch_bounds__(NW * 32) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                               __nv_bfloat16* __restrict__ out, int nstrip, int NU) {
  __shared__ float red[NW][32][4];
  __shared__ int ctr;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, strip = blockIdx.x;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  if (MODE == 1 || MODE == 3) { if (threadIdx.x == 0) ctr = NW * ST; __syncthreads(); }
  const int KU = NU / NW;
  Unit q[ST];
  int qi[ST];
#pragma unroll
  for (int i = 0; i < ST; i++) {
    qi[i] = (MODE == 0 || MODE == 4) ? warp * KU + i : warp * ST + i;
    if ((MODE == 0 || MODE == 4) ? i < KU : qi[i] < NU) load_unit(q[i], w, x, qi[i], strip, nstrip, lane);
  }
  if (MODE == 0) {
    for (int j = 0; j < KU; j += ST) {
#pragma unroll
      for (int i = 0; i < ST; i++) {
        if (j + i < KU) {
          proc_unit(q[i], acc, lane);
          if (j + i + ST < KU) load_unit(q[i], w, x, warp * KU + j + i + ST, strip, nstrip, lane);
        }
      }
    }
  } else if (MODE == 3 || MODE == 4) {
    // next-early: one unit in flight; claim the next unit before waiting on the current one, copy the current unit,
    // issue the next unit's loads, then decode / mma the copy
    int cur = qi[0];
    int j = 0;
    while (cur < NU) {
      int nx;
      if (MODE == 3) { nx = 0; if (lane == 0) nx = atomicAdd(&ctr, 1); nx = __shfl_sync(0xffffffffu, nx, 0); }
      else { j++; nx = j < KU ? warp * KU + j : NU; }
      Unit cp = q[0];
      asm volatile("" :: "r"(cp.w0.x), "r"(cp.w1.x), "r"(cp.w2.x), "r"(cp.xa.x), "r"(cp.w0.y) : "memory");
      if (nx < NU) load_unit(q[0], w, x, nx, strip, nstrip, lane);
      proc_unit(cp, acc, lane);
      cur = nx;
    }
  } else {
    bool live = true;
    while (live) {
#pragma unroll
      for (int i = 0; i < ST; i++) {
        if (qi[i] < NU) {
          proc_unit(q[i], acc, lane);
          int nx = 0;
          if (lane == 0) nx = atomicAdd(&ctr, 1);
          nx = __shfl_sync(0xffffffffu, nx, 0);
          qi[i] = nx;
          if (nx < NU) load_unit(q[i], w, x, nx, strip, nstrip, lane);
        }
      }
      live = false;
#pragma unroll
      for (int i = 0; i < ST; i++) live |= qi[i] < NU;
    }
  }
#pragma unroll
  for (int e = 0; e < 4; e++) red[warp][lane][e] = acc[e];
  __syncthreads();
  if (threadIdx.x < 32) {
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i = 0; i < NW; i++) for (int e = 0; e < 4; e++) v[e] += red[i][threadIdx.x][e];
    const int g = threadIdx.x >> 2, c = threadIdx.x & 3;
    if (c == 0) { out[strip * 16 + g] = __float2bfloat16(v[0]); out[strip * 16 + g + 8] = __float2bfloat16(v[2]); }
  }
}
// pure stream: the same loads, no decode / mma (xor fold)
template <int NW, int ST>
__global__ void __launch_bounds__(NW * 32) stream(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                 __nv_bfloat16* __restrict__ out, int nstrip, int NU) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, strip = blockIdx.x;
  const int KU = NU / NW;
  uint32_t a = 0;
  Unit q[ST];
#pragma unroll
  for (int i = 0; i < ST; i++) if (i < KU) load_unit(q[i], w, x, warp * KU + i, strip, nstrip, lane);
  for (int j = 0; j < KU; j += ST)
#pragma unroll
    for (int i = 0; i < ST; i++)
      if (j + i < KU) {
        a ^= q[i].w0.x ^ q[i].w1.y ^ q[i].w2.z ^ q[i].xa.x;
        if (j + i + ST < KU) load_unit(q[i], w, x, warp * KU + j + i + ST, strip, nstrip, lane);
      }
  if (a == 0x12345678u) out[0] = __float2bfloat16(1.f);
}
}  // namespace dyn

void dyn_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NW, int64_t ST, int64_t MODE) {
  const int nstrip = out.size(0) / 16, NU = x.size(0) / 64;
  auto st = at::cuda::getCurrentCUDAStream();
#define L(nw, s, md) if (NW == nw && ST == s && MODE == md) { \
    if (md != 2) dyn::kern<nw, s, md><<<nstrip, nw * 32, 0, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), nstrip, NU); \
    else dyn::stream<nw, s><<<nstrip, nw * 32, 0, st>>>((const uint8_t*)w.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), nstrip, NU); \
    return; }
  L(16, 1, 3) L(16, 1, 4) L(8, 1, 3) L(8, 1, 4) L(32, 1, 3) L(32, 1, 4) L(32, 1, 0) L(32, 1, 1) L(16, 1, 0) L(16, 2, 0) L(16, 1, 1) L(16, 2, 1) L(16, 1, 2) L(16, 2, 2) L(8, 2, 0) L(8, 2, 1) L(8, 4, 0) L(8, 4, 1) L(16, 4, 0) L(16, 4, 1)
#undef L
  TORCH_CHECK(false, "no inst");
}
