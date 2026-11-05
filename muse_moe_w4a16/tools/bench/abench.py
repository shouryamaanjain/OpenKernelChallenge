"""A-path decode microbenchmark (granule layout): W warps, each decodes KG granules (128 K each) of MT m-tiles per
'unit' with B in registers (8 tokens), mma.sync m16n8k16; reports cycles per 36 KB-equivalent unit per SM."""
import os
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch, sys, fcntl
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2((q << 3) & 0x81C081C0u, Sh);
  a2 = hmul2((q << 6) & 0x81C081C0u, Sg);
  a3 = hmul2(((q >> 3) & 0x01800180u) | ((q >> 7) & 0x00400040u) | ((q << 1) & 0x80008000u), Sh);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int GRAN = 1152;
// one unit: MT m-tiles x 4096 K; warp w takes granules [KG w, KG w + KG) of each m-tile
template <int KG, int MT>
__device__ __forceinline__ void unit(const unsigned char* st, int warp, int lane, const uint4 (&bq)[2 * KG][2], float (&acc)[MT][4]) {
  float acc2[MT][4] = {};
#pragma unroll
  for (int G = 0; G < KG; G++) {
#pragma unroll
    for (int m = 0; m < MT; m++) {
      const unsigned char* gr = st + (m * 32 + warp * KG + G) * GRAN;
      const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
        const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
        for (int s = 0; s < 4; s++) {
          uint32_t a0, a1, a2, a3;
          dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
          const uint4& b = bq[2 * G + jj][s >> 1];
          mma16816((s & 1) ? acc2[m] : acc[m], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; m++)
#pragma unroll
    for (int k = 0; k < 4; k++) acc[m][k] += acc2[m][k];
}
template <int KG, int MT>
__global__ void bench(int iters, float* out, long long* cyc) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int bytes = MT * 32 * GRAN;
  for (int i = threadIdx.x; i < bytes / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = i * 2654435761u;
  volatile int* zero = reinterpret_cast<volatile int*>(sm + bytes);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  uint4 bq[2 * KG][2];
  for (int j = 0; j < 2 * KG; j++) { bq[j][0] = make_uint4(lane, j, 3, 4); bq[j][1] = make_uint4(5, lane, 7, j); }
  float acc[MT][4] = {};
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) { const int off = *zero; unit<KG, MT>(sm + off, warp, lane, bq, acc); }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 32 + warp] = t1 - t0;
  float sum = 0.f;
  for (int m = 0; m < MT; m++) sum += acc[m][0] + acc[m][3];
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}
template <int KG, int MT> void launch(int iters, float* out, long long* cyc) {
  const int nw = 32 / KG;  // warps cover the 32 granules
  const int smem = MT * 32 * GRAN + 16;
  cudaFuncSetAttribute(bench<KG, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bench<KG, MT><<<132, nw * 32, smem>>>(iters, out, cyc);
}
void run(int64_t v, int64_t iters, torch::Tensor out, torch::Tensor cyc) {
  float* o = out.data_ptr<float>(); long long* c = (long long*)cyc.data_ptr();
  switch (v) {
    case 0: launch<4, 1>(iters, o, c); break;   // 8 warps x 512 K, 1 m-tile (current)
    case 1: launch<4, 2>(iters, o, c); break;   // 8 warps x 512 K, 2 m-tiles
    case 2: launch<2, 1>(iters, o, c); break;   // 16 warps x 256 K, 1 m-tile
    case 3: launch<2, 2>(iters, o, c); break;   // 16 warps x 256 K, 2 m-tiles
  }
}
'''
m = load_inline('abench_v1', cpp_sources='void run(int64_t v, int64_t iters, torch::Tensor out, torch::Tensor cyc);', cuda_sources=CU,
                functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math', '-Xptxas', '-v'])
out = torch.zeros(132 * 1024, device='cuda'); cyc = torch.zeros(132 * 32, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for v, name, nw, mt in [(0, '8w x 512K x 1mt', 8, 1), (1, '8w x 512K x 2mt', 8, 2), (2, '16w x 256K x 1mt', 16, 1), (3, '16w x 256K x 2mt', 16, 2)]:
    m.run(v, 10, out, cyc); torch.cuda.synchronize()
    m.run(v, 200, out, cyc); torch.cuda.synchronize()
    c = cyc.view(132, 32)[:, :nw].float().mean().item() / 200
    print(f'{name:18s}: {c:7.0f} cycles per unit-iteration -> per 36 KB m-tile {c / mt:7.0f} cycles')
