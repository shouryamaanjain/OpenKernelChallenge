"""A-unit boundary cost: decode + mma.sync over units with a per-unit boundary (acc drain, partial store to shared,
named-barrier handshake), (a) 8 warps x 512 K on the same unit, (b) two staggered groups of 4 warps x 1024 K."""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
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
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int GR = 1152;
// G granules of decode + mma from shared (piece), B fragments bq[2G][2]
template <int G>
__device__ __forceinline__ void granules(const unsigned char* piece, int lane, const uint4 (&bq)[2 * G][2], float (&acc)[4]) {
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int g = 0; g < G; g++) {
    const unsigned char* gr = piece + g * GR;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * g + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}
// MODE 0: 8 warps x 4 granules per unit, boundary = STS partial + bar.sync 256
// MODE 1: 2 groups x 4 warps x 8 granules per unit, boundary = STS partial + bar.sync 128 (per group barrier id)
// MODE 2: like 0 without any boundary (reference)
template <int MODE>
__global__ void __launch_bounds__(256, 1) bench(const unsigned char* gsrc, int units, float* out, long long* cyc) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int bytes = 32 * GR;
  for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(gsrc)[i % 2304];
  float4* part = reinterpret_cast<float4*>(sm + bytes);
  volatile int* zero = reinterpret_cast<volatile int*>(sm + bytes + 8 * 32 * 16 * 2);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  constexpr int G = (MODE == 1 || MODE == 3 || MODE == 4) ? 8 : 4;
  uint4 bq[2 * G][2];
#pragma unroll
  for (int j = 0; j < 2 * G; j++) { bq[j][0] = make_uint4(lane, j, 1, 2); bq[j][1] = make_uint4(j, lane, 3, 4); }
  float tot = 0.f;
  const int grp = warp >> 2;
  const long long t0 = clock64();
  // MODE 1: group 1 starts half a unit late
  if ((MODE == 1) && grp == 1) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    granules<4>(sm + (warp * 4) % 32 * GR, lane, *reinterpret_cast<const uint4 (*)[8][2]>(&bq), acc);
    tot += acc[0];
  }
  for (int u = 0; u < units; u++) {
    const int off = *zero;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const unsigned char* piece = sm + off + ((MODE == 1 || MODE == 3 || MODE == 4) ? (warp & 3) * 8 : warp * 4) * GR;
    granules<G>(piece, lane, bq, acc);
    if (MODE != 2 && MODE != 4) {
      part[(u & 1) * 256 + warp * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      if (MODE == 0) asm volatile("bar.sync 1, 256;" ::: "memory");
      else if (grp == 0) asm volatile("bar.sync 1, 128;" ::: "memory");
      else asm volatile("bar.sync 2, 128;" ::: "memory");
    } else {
      tot += acc[0] + acc[1] + acc[2] + acc[3];
    }
  }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  out[blockIdx.x * 256 + threadIdx.x] = tot + part[warp * 32 + lane].x;
}
template <int MODE> void L(const unsigned char* s, int units, float* out, long long* cyc) {
  const int smem = 32 * GR + 8 * 32 * 16 * 2 + 64;
  cudaFuncSetAttribute(bench<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bench<MODE><<<132, 256, smem>>>(s, units, out, cyc);
}
void run(torch::Tensor src, int64_t mode, int64_t units, torch::Tensor out, torch::Tensor cyc) {
  auto s = (const unsigned char*)src.data_ptr(); float* o = out.data_ptr<float>(); long long* c = (long long*)cyc.data_ptr();
  if (mode == 0) L<0>(s, units, o, c);
  if (mode == 1) L<1>(s, units, o, c);
  if (mode == 2) L<2>(s, units, o, c);
  if (mode == 3) L<3>(s, units, o, c);
  if (mode == 4) L<4>(s, units, o, c);
}
'''
m = load_inline('aunit_bench2', cpp_sources='void run(torch::Tensor src, int64_t mode, int64_t units, torch::Tensor out, torch::Tensor cyc);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'], verbose=False)
src = torch.randint(0, 255, (2304 * 16,), dtype=torch.uint8, device='cuda')
src[::2] &= 0x77
out = torch.zeros(132 * 256, device='cuda'); cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for mode, name, per in [(2, 'no boundary (8w x 4 gran)', 1), (4, 'no boundary (8w x 8 gran)', 2), (0, '8 warps same unit + boundary', 1), (3, '2 groups, no stagger', 2), (1, '2 staggered groups x 4 warps', 2)]:
    m.run(src, mode, 10, out, cyc); torch.cuda.synchronize()
    m.run(src, mode, 1000, out, cyc); torch.cuda.synchronize()
    cy = cyc.float().mean().item() / 1000 / per  # per 36 KB unit (mode 1: each group unit = 1 unit; 2 groups -> per = 2)
    print(f'{name:32s}: {cy:7.1f} cycles per unit (36 KB)')
