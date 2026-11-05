"""A16 prototype: one 36 KB A unit (16 rows x 4096 K) split over NC consumer warps (K slice 4096/NC each), B fragments
for NT tokens (8 or 16) in registers, NT/8 MMAs per decoded word. Compiled with the register budget the kernel would
give consumers (MAXR), reports spills and cycles per unit. Compares 8 warps x 512 K (today) with 16 warps x 256 K."""
import os, sys, fcntl, subprocess
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
constexpr int GRAN = 1152;
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg); a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg); a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh); }
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
// G4 granules per warp (4: 8 warps, 2: 16 warps); NG token groups of 8 (1 or 2)
template <int G4, int NG>
__device__ __forceinline__ void unit(const unsigned char* piece, int lane, const uint4 (&bq)[NG][2 * G4][2], float (&acc)[NG][4]) {
#pragma unroll
  for (int G = 0; G < G4; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#pragma unroll
        for (int g = 0; g < NG; g++) {
          const uint4& b = bq[g][j][s >> 1];
          mma16816(acc[g], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        }
      }
    }
  }
}
template <int NC, int NG>
__global__ void __launch_bounds__((NC + 4) * 32, 1) bench(const unsigned char* g, int units, long long* cyc, float* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  constexpr int G4 = 32 / NC;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < 4 * 36864 / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(g)[i];
  volatile int* zero = reinterpret_cast<volatile int*>(sm + 4 * 36864);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  if (warp >= NC) { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(SUPR)); return; }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(MAXR));
  uint4 bq[NG][2 * G4][2];
#pragma unroll
  for (int gg = 0; gg < NG; gg++)
#pragma unroll
    for (int j = 0; j < 2 * G4; j++)
#pragma unroll
      for (int h = 0; h < 2; h++) bq[gg][j][h] = make_uint4(0x3f803f80u ^ (lane * 7 + j + gg), 0x3f803f80u ^ (lane + h), 0x3f80u + j, 0x3f800000u + h);
  float tot = 0.f;
  const long long t0 = clock64();
  for (int u = 0; u < units; u++) {
    const int slot = (u + *zero) & 3;
    float acc[NG][4];
#pragma unroll
    for (int gg = 0; gg < NG; gg++) for (int k = 0; k < 4; k++) acc[gg][k] = 0.f;
    unit<G4, NG>(sm + slot * 36864 + warp * G4 * GRAN, lane, bq, acc);
#pragma unroll
    for (int gg = 0; gg < NG; gg++) tot += acc[gg][0] + acc[gg][1] + acc[gg][2] + acc[gg][3];
  }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 32 + warp] = t1 - t0;
  out[blockIdx.x * 1024 + threadIdx.x] = tot;
}
template <int NC, int NG> void launch(const unsigned char* s, int units, long long* cyc, float* out) {
  const int smem = 4 * 36864 + 64;
  cudaFuncSetAttribute(bench<NC, NG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bench<NC, NG><<<132, (NC + 4) * 32, smem>>>(s, units, cyc, out);
}
void run(torch::Tensor src, int64_t nc, int64_t ng, int64_t units, torch::Tensor cyc, torch::Tensor out) {
  auto s = (const unsigned char*)src.data_ptr(); long long* c = (long long*)cyc.data_ptr(); float* o = out.data_ptr<float>();
  if (nc == NCW && ng == 1) launch<NCW, 1>(s, units, c, o);
  if (nc == NCW && ng == 2) launch<NCW, 2>(s, units, c, o);
}
'''
res = []
for nc, maxr, supr in ((8, 224, 56),):
    name = f'a16loop_{nc}_{maxr}'
    m = load_inline(name, cpp_sources='void run(torch::Tensor src, int64_t nc, int64_t ng, int64_t units, torch::Tensor cyc, torch::Tensor out);',
                    cuda_sources=CU, functions=['run'], verbose=True,
                    extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math', f'-DNCW={nc}', f'-DMAXR={maxr}', f'-DSUPR={supr}', '-Xptxas=-v'])
    src = torch.randint(0, 256, (4 * 36864,), dtype=torch.uint8, device='cuda')
    v = src.view(4 * 32, 1152); v[:, 1024:] &= 0x7F
    cyc = torch.zeros(132 * 32, dtype=torch.int64, device='cuda'); out = torch.zeros(132 * 1024, device='cuda')
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    for ng in (1, 2):
        m.run(src, nc, ng, 20, cyc, out); torch.cuda.synchronize()
        m.run(src, nc, ng, 400, cyc, out); torch.cuda.synchronize()
        per = cyc.view(132, 32)[:, :nc].double().median().item() / 400
        print(f'{nc:2d} warps (setmaxnreg {maxr}), {8 * ng:2d} tokens: {per:7.1f} cycles per 36 KB unit', flush=True)
    lk.close()
