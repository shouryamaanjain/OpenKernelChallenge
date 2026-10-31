# A-loop decode throughput vs warps per SM (smem-resident codes, no TMA): cycles per word-step per SMSP.
import torch, sys
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r); }
__device__ __forceinline__ void dq(uint32_t q, uint32_t Sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = bmul2l(q & 0x81C081C0u, Sp);
  a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
  a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
  a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp); }
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1) : "memory"); }
__device__ __forceinline__ uint4 lds128(const void* p) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory"); return v; }
__device__ __forceinline__ uint32_t lds32(const void* p) {
  uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"((uint32_t)__cvta_generic_to_shared(p)) : "memory"); return v; }
template <int MODE>
__global__ void __launch_bounds__(512, 1) k(float* out, int iters, long long* cyc) {
  __shared__ __align__(16) unsigned char sm[36864];
  for (int i = threadIdx.x; i < 36864 / 4; i += blockDim.x) reinterpret_cast<uint32_t*>(sm)[i] = i * 2654435761u;
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);
  float acc[4] = {0, 0, 0, 0}, acc2[4] = {0, 0, 0, 0}, acc3[4] = {0, 0, 0, 0}, acc4[4] = {0, 0, 0, 0};
  uint32_t bx = lane * 3u, by = lane * 5u;
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    const unsigned char* piece = sm + (warp & 7) * 4608;
#pragma unroll
    for (int G = 0; G < 4; G++) {
      const unsigned char* gr = piece + G * 1152;
      const uint32_t sw = lds32(gr + 1024 + lane * 4);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint4 q4 = lds128(gr + jj * 512 + lane * 16);
        const uint32_t Sp = __byte_perm(sw, 0, 0x4040u | (jj * 2) | ((jj * 2 + 1) << 8)) * k16 + 0x70007000u;
        uint32_t a0, a1, a2, a3;
        if (MODE == 0) {
          dq(q4.x, Sp, a0, a1, a2, a3); mma(acc, a0, a1, a2, a3, bx, by);
          dq(q4.y, Sp, a0, a1, a2, a3); mma(acc2, a0, a1, a2, a3, bx, by);
          dq(q4.z, Sp, a0, a1, a2, a3); mma(acc, a0, a1, a2, a3, bx, by);
          dq(q4.w, Sp, a0, a1, a2, a3); mma(acc2, a0, a1, a2, a3, bx, by);
        } else if (MODE == 2) {
          dq(q4.x, Sp, a0, a1, a2, a3); mma(acc, a0, a1, a2, a3, bx, by);
          dq(q4.y, Sp, a0, a1, a2, a3); mma(acc2, a0, a1, a2, a3, bx, by);
          dq(q4.z, Sp, a0, a1, a2, a3); mma(acc3, a0, a1, a2, a3, bx, by);
          dq(q4.w, Sp, a0, a1, a2, a3); mma(acc4, a0, a1, a2, a3, bx, by);
        } else {  // decode only: fold the registers into a sink
          dq(q4.x, Sp, a0, a1, a2, a3); bx ^= a0 ^ a1 ^ a2 ^ a3;
          dq(q4.y, Sp, a0, a1, a2, a3); by ^= a0 ^ a1 ^ a2 ^ a3;
          dq(q4.z, Sp, a0, a1, a2, a3); bx += a0 ^ a1 ^ a2 ^ a3;
          dq(q4.w, Sp, a0, a1, a2, a3); by += a0 ^ a1 ^ a2 ^ a3;
        }
      }
    }
  }
  long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 64 + warp] = t1 - t0;
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc[0] + acc2[1] + acc[2] + acc2[3] + acc3[0] + acc4[1] + acc3[2] + acc4[3] + (float)(bx + by);
}
void run(torch::Tensor out, torch::Tensor cyc, int64_t warps, int64_t iters, int64_t mode) {
  if (mode == 0) k<0><<<132, warps * 32>>>(out.data_ptr<float>(), (int)iters, reinterpret_cast<long long*>(cyc.data_ptr<int64_t>()));
  else if (mode == 2) k<2><<<132, warps * 32>>>(out.data_ptr<float>(), (int)iters, reinterpret_cast<long long*>(cyc.data_ptr<int64_t>()));
  else k<1><<<132, warps * 32>>>(out.data_ptr<float>(), (int)iters, reinterpret_cast<long long*>(cyc.data_ptr<int64_t>()));
}
"""
m = load_inline("aipc_w4", cpp_sources="void run(torch::Tensor out, torch::Tensor cyc, int64_t warps, int64_t iters, int64_t mode);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"])
out = torch.zeros(132 * 1024, device="cuda")
cyc = torch.zeros(132 * 64, dtype=torch.int64, device="cuda")
iters = 400
for mode in (0, 2):
    for w in (4, 8, 12, 16):
        m.run(out, cyc, w, iters, mode); torch.cuda.synchronize()
        c = cyc.view(132, 64)[:, :w].double()
        cmax = c.max().item()
        # words per warp per iteration: 4 granules x 2 jj x 4 = 32; per SMSP: w / 4 warps
        ws_per_smsp = 32 * iters * w / 4
        print(f"mode {'acc2' if mode == 0 else 'acc4'} warps {w:2d}: {cmax / ws_per_smsp:6.2f} cycles per word-step per SMSP", flush=True)
