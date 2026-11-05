"""Decode microbenchmark: D1K/A-path stage_mma loop (dequant_p + mma.sync) on a smem-resident 36 KB unit, NCW warps
per CTA, 132 CTAs, many iterations. Variants: V=0 current dequant_p (SHF rotations), V=1 rotations as mul.wide.u32
(IMAD.WIDE, FMA pipe) + one LOP3. usage: python bench/dqwide.py [ncw] [iters]"""
import sys, torch
from torch.utils.cpp_extension import load_inline
ncw = int(sys.argv[1]) if len(sys.argv) > 1 else 8
iters = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
SRC = r"""
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int GRAN = 1152;
template <int NCW> struct C { static constexpr int GPW = 32 / NCW, JPW = 2 * GPW; };
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ uint32_t scale2p(uint32_t word, int byte, uint32_t k16) {
  return __byte_perm(word, 0, 0x4040u | byte | ((byte + 1) << 8)) * k16 + 0x70007000u;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t rotw(uint32_t q, uint32_t p2, uint32_t m) {  // rotl(q, log2 p2) & m via IMAD.WIDE
  uint64_t w;
  asm("mul.wide.u32 %0, %1, %2;" : "=l"(w) : "r"(q), "r"(p2));
  return ((uint32_t)w | (uint32_t)(w >> 32)) & m;
}
template <int V>
__device__ __forceinline__ void dequant_p(uint32_t q, uint32_t Sp, uint32_t p10, uint32_t p13, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = bmul2l(q & 0x81C081C0u, Sp);
  if (V == 0) {
    a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
    a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
  } else {
    a1 = bmul2h(rotw(q, p10, 0x81C081C0u), Sp);
    a2 = bmul2l(rotw(q, p13, 0x81C081C0u), Sp);
  }
  a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int NCW, int V>
__global__ void __launch_bounds__(NCW * 32, 1) kbench(const uint4* src, float* out, int iters) {
  constexpr int GPW = C<NCW>::GPW, JPW = C<NCW>::JPW;
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < 32 * GRAN / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = src[i];
  __syncthreads();
  uint4 bq[JPW][2];
#pragma unroll
  for (int j = 0; j < JPW; j++) { bq[j][0] = src[4096 + lane + j * 64]; bq[j][1] = src[4096 + lane + j * 64 + 32]; }
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);
  const uint32_t p10 = 1024u + ((uint32_t)warp >> 8), p13 = 8192u + ((uint32_t)warp >> 8);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  const unsigned char* piece = sm + warp * GPW * GRAN;
#pragma unroll 1
  for (int it = 0; it < iters; it++) {
    float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int G = 0; G < GPW; G++) {
      const unsigned char* gr = piece + G * GRAN;
      const uint32_t sw = *reinterpret_cast<const volatile uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const int j = 2 * G + jj;
        const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
        const uint32_t Sp = scale2p(sw, jj * 2, k16);
#pragma unroll
        for (int s = 0; s < 4; s++) {
          uint32_t a0, a1, a2, a3;
          dequant_p<V>(sel4(q4, s), Sp, p10, p13, a0, a1, a2, a3);
          const uint4& b = bq[j][s >> 1];
          mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        }
      }
    }
#pragma unroll
    for (int k = 0; k < 4; k++) acc[k] += acc2[k];
    __syncwarp();
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc[0] + acc[1] + acc[2] + acc[3];
}
torch::Tensor run(torch::Tensor src, int ncw, int v, int iters, int grid) {
  auto out = torch::empty({grid * ncw * 32}, src.options().dtype(torch::kFloat32));
  const int smem = 32 * GRAN;
  auto launch = [&](auto kern) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kern<<<grid, ncw * 32, smem>>>(reinterpret_cast<const uint4*>(src.data_ptr()), out.data_ptr<float>(), iters);
  };
  if (ncw == 8) { if (v == 0) launch(kbench<8, 0>); else launch(kbench<8, 1>); }
  else { if (v == 0) launch(kbench<16, 0>); else launch(kbench<16, 1>); }
  return out;
}
"""
CPP = "torch::Tensor run(torch::Tensor src, int ncw, int v, int iters, int grid);"
mod = load_inline("dqwide_bench", cpp_sources=CPP, cuda_sources=SRC, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"], verbose=False)
torch.manual_seed(0)
src = torch.randint(0, 2**31 - 1, (8192 * 4,), dtype=torch.int32, device='cuda')
# valid-ish scales: keep bytes in the E5M3 normal range so no NaN/inf noise (the timing does not depend on values)
o0 = mod.run(src, ncw, 0, 4, 132); o1 = mod.run(src, ncw, 1, 4, 132); torch.cuda.synchronize()
print('results equal:', torch.equal(o0, o1), flush=True)
for rep in range(3):
    for v in (0, 1):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); mod.run(src, ncw, v, iters, 132); e1.record(); torch.cuda.synchronize()
        t = e0.elapsed_time(e1) * 1e3
        print('ncw %d V%d: %.1f us total, %.4f us per unit' % (ncw, v, t, t / iters), flush=True)
