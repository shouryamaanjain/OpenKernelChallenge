"""Decode throughput (H100, all SMs, 2 warps per SMSP, ILP 4 words per thread): current dequant (2 funnel shifts) vs
variants that rotate with IMAD.WIDE (FMA pipe). Checks bitwise equality of the decoded registers. With 'mma' every
decoded word also feeds one mma.sync m16n8k16 (like the A loop).
usage: python bench/decode2.py"""
import os, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t r; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t rot_imad(uint32_t q, int k) {
  uint64_t p; asm("mul.wide.u32 %0, %1, %2;" : "=l"(p) : "r"(q), "r"(1u << k));
  uint32_t r; asm("lop3.b32 %0, %1, %2, 0x81C081C0, 0xA8;" : "=r"(r) : "r"((uint32_t)p), "r"((uint32_t)(p >> 32)));  // (a|b)&c
  return r;
}
template <int V>
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  if (V == 0) {
    a0 = hmul2(q & 0x81C081C0u, Sg);
    a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
    a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
    a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
  } else {
    a0 = hmul2(q & 0x81C081C0u, Sg);
    a1 = hmul2(rot_imad(q, 10), Sh);
    a2 = hmul2(rot_imad(q, 13), Sg);
    a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
  }
}
__device__ __forceinline__ void mma16816(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int V, int MMA>
__global__ void __launch_bounds__(512, 1) k(const uint4* src, uint32_t* out, long long* cyc, int iters) {
  extern __shared__ uint4 sm[];
  const int tid = threadIdx.x;
  for (int i = tid; i < 2048; i += blockDim.x) sm[i] = src[i];
  __syncthreads();
  uint32_t acc = 0; float d[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t Sg = 0x3f803f80u, Sh = 0x3f803f80u;
  const long long t0 = clock64();
#pragma unroll 1
  for (int it = 0; it < iters; it++) {
    const uint4 q = sm[(it * 64 + tid) & 2047];
    uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int j = 0; j < 4; j++) {
      uint32_t a0, a1, a2, a3;
      dequant<V>(w[j], Sg, Sh, a0, a1, a2, a3);
      if (MMA) mma16816(d, a0, a1, a2, a3, 0x3f803f80u, 0x3f803f80u);
      else acc += a0 ^ a1 ^ a2 ^ a3;
    }
  }
  const long long t1 = clock64();
  out[blockIdx.x * blockDim.x + tid] = acc + __float_as_uint(d[0] + d[1] + d[2] + d[3]);
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
}
template <int V>
__global__ void check(const uint32_t* q, uint32_t* o, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { uint32_t a0, a1, a2, a3; dequant<V>(q[i], 0x3f803f80u, 0x40004000u, a0, a1, a2, a3); o[4*i]=a0; o[4*i+1]=a1; o[4*i+2]=a2; o[4*i+3]=a3; }
}
torch::Tensor run(int v, int mma, torch::Tensor src, int iters, int nt) {
  auto o = torch::zeros({132 * 512}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  auto c = torch::zeros({132}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint4* s = (const uint4*)src.data_ptr(); uint32_t* op = (uint32_t*)o.data_ptr(); long long* cp = (long long*)c.data_ptr();
  if (v == 0 && mma == 0) { cudaFuncSetAttribute(k<0,0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768); k<0,0><<<132, nt, 32768>>>(s, op, cp, iters); }
  if (v == 1 && mma == 0) { cudaFuncSetAttribute(k<1,0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768); k<1,0><<<132, nt, 32768>>>(s, op, cp, iters); }
  if (v == 0 && mma == 1) { cudaFuncSetAttribute(k<0,1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768); k<0,1><<<132, nt, 32768>>>(s, op, cp, iters); }
  if (v == 1 && mma == 1) { cudaFuncSetAttribute(k<1,1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 32768); k<1,1><<<132, nt, 32768>>>(s, op, cp, iters); }
  return c;
}
torch::Tensor chk(int v, torch::Tensor q) {
  auto o = torch::zeros({q.numel() * 4}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  int n = q.numel();
  if (v == 0) check<0><<<(n + 255) / 256, 256>>>((const uint32_t*)q.data_ptr(), (uint32_t*)o.data_ptr(), n);
  else check<1><<<(n + 255) / 256, 256>>>((const uint32_t*)q.data_ptr(), (uint32_t*)o.data_ptr(), n);
  return o;
}
'''
m = load_inline('decode3', 'torch::Tensor run(int v, int mma, torch::Tensor src, int iters, int nt);\ntorch::Tensor chk(int v, torch::Tensor q);',
                cuda_sources=[CU], functions=['run', 'chk'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'])
q = torch.randint(-2**31, 2**31 - 1, (1 << 20,), dtype=torch.int64, device='cuda').to(torch.int32)
print('bitwise equal:', torch.equal(m.chk(0, q), m.chk(1, q)), flush=True)
src = torch.randint(-2**31, 2**31 - 1, (2048 * 4,), dtype=torch.int64, device='cuda').to(torch.int32)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
IT = 20000
for nt in (256, 384, 512):
  for mma in (0, 1):
    for v in (0,):
        m.run(v, mma, src, IT, nt); torch.cuda.synchronize()
        c = m.run(v, mma, src, IT, nt); torch.cuda.synchronize()
        cyc = c.double().median().item()
        wps = nt // 128
        print(f'{wps} warps/SMSP {"mma " if mma else "    "} V{v}: {cyc / (wps * IT * 4):5.2f} cycles per warp-word per SMSP', flush=True)
