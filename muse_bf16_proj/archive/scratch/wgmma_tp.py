# wgmma throughput microbenchmark: RS (A from registers) vs SS, m64nNk16, NWG warpgroups per CTA, 1 CTA per SM.
import torch, statistics, fcntl
from torch.utils.cpp_extension import load_inline
def wgmma_rs(n):
    nreg = n // 2
    outs = ", ".join(f"%{i}" for i in range(nreg)); a0 = nreg
    s = f'''__device__ __forceinline__ void rs{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\nwgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{a0},%{a0+1},%{a0+2},%{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n}}\\n" : '''
    s += ", ".join(f'"+f"(d[{i}])' for i in range(nreg)) + ''' : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
'''
    s += f'''__device__ __forceinline__ void ss{n}(float* d, uint64_t da, uint64_t db) {{
  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\nwgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, %{a0}, %{a0+1}, p, 1, 1, 0, 0;\\n}}\\n" : '''
    s += ", ".join(f'"+f"(d[{i}])' for i in range(nreg)) + ''' : "l"(da), "l"(db));
}
'''
    return s
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
""" + wgmma_rs(128) + wgmma_rs(256) + r"""
__device__ __forceinline__ uint64_t mdesc(uint32_t saddr) { uint64_t d = 0; d |= (uint64_t)((saddr >> 4) & 0x3FFF); d |= (uint64_t)(1024 >> 4) << 32; d |= (uint64_t)1 << 62; return d; }
template <int N, bool RS, int DEC>
__global__ void __launch_bounds__(256, 1) k(float* out, int iters);
// double-buffered A: decode into the buffer not read by the in-flight group
template <int N, int DEC, int WAITN>
__global__ void __launch_bounds__(256, 1) k2(float* out, int iters) {
  extern __shared__ __align__(1024) unsigned char sm[];
  for (int i = threadIdx.x; i < 64 * 1024 / 4; i += blockDim.x) ((uint32_t*)sm)[i] = 0x3c003c00u ^ i;
  __syncthreads();
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sm);
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  uint32_t A0[4] = {0x3c003c00u, 0x3c003c01u, 0x3c003c02u, 0x3c003c03u}, A1[4] = {0x3c003c04u, 0x3c003c05u, 0x3c003c06u, 0x3c003c07u};
  uint32_t src = threadIdx.x;
  const int lane = threadIdx.x & 31;
  auto step = [&](uint32_t (&a)[4]) {
    uint32_t t0 = src, t1 = src ^ 7, t2 = src + 3, t3 = src * 5;
#pragma unroll
    for (int j = 0; j < DEC; j++) { t0 = t0 * 3 + lane; t1 ^= t0 >> 3; t2 += t1; t3 = __byte_perm(t2, t3, 0x5140); }
    a[0] = t0; a[1] = t1; a[2] = t2; a[3] = t3;
    src = t3 ^ t0;
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; s++) { if (N == 128) rs128(acc, a[0], a[1], a[2], a[3], mdesc(sb) + 2 * s); else rs256(acc, a[0], a[1], a[2], a[3], mdesc(sb) + 2 * s); }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(WAITN) : "memory");
  };
  for (int it = 0; it < iters; it += 2) { step(A0); step(A1); }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  float s = 0; for (int i = 0; i < N / 2; i++) s += acc[i];
  if (s == 1.2345f) out[threadIdx.x] = s;
}
template <int N, bool RS, int DEC>
__global__ void __launch_bounds__(256, 1) k(float* out, int iters) {
  extern __shared__ __align__(1024) unsigned char sm[];
  for (int i = threadIdx.x; i < 64 * 1024 / 4; i += blockDim.x) ((uint32_t*)sm)[i] = 0x3c003c00u ^ i;
  __syncthreads();
  const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sm);
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  uint32_t a[4] = {0x3c003c00u, 0x3c003c01u, 0x3c003c02u, 0x3c003c03u};
  const int lane = threadIdx.x & 31;
  for (int it = 0; it < iters; it++) {
    if (DEC) {  // emulate the decode: DEC dependent ALU ops per register
#pragma unroll
      for (int j = 0; j < DEC; j++) { a[0] = a[0] * 3 + lane; a[1] ^= a[0] >> 3; a[2] += a[1]; a[3] = __byte_perm(a[2], a[3], 0x5140); }
    }
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
    for (int s = 0; s < 4; s++) {
      if (RS) { if (N == 128) rs128(acc, a[0], a[1], a[2], a[3], mdesc(sb) + 2 * s); else rs256(acc, a[0], a[1], a[2], a[3], mdesc(sb) + 2 * s); }
      else { if (N == 128) ss128(acc, mdesc(sb + 32768) + 2 * s, mdesc(sb) + 2 * s); else ss256(acc, mdesc(sb + 32768) + 2 * s, mdesc(sb) + 2 * s); }
    }
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
  }
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  float s = 0; for (int i = 0; i < N / 2; i++) s += acc[i];
  if (s == 1.2345f) out[threadIdx.x] = s;
}
void run(torch::Tensor out, int64_t N, int64_t rs, int64_t nwg, int64_t dec, int64_t iters) {
  auto st = at::cuda::getCurrentCUDAStream();
  int smem = 64 * 1024;
#define K(n, r, d) if (N == n && rs == r && dec == d) { auto f = k<n, r, d>; cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); f<<<132, nwg * 128, smem, st>>>(out.data_ptr<float>(), (int)iters); return; }
  K(128, 1, 0) K(128, 0, 0) K(256, 1, 0) K(256, 0, 0) K(128, 1, 8) K(128, 1, 16) K(256, 1, 16)
#define K2(n, d, w) if (N == n && rs == 10 + w && dec == d) { auto f = k2<n, d, w>; cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); f<<<132, nwg * 128, smem, st>>>(out.data_ptr<float>(), (int)iters); return; }
  K2(128, 16, 1) K2(128, 16, 2) K2(128, 32, 1) K2(256, 16, 1) K2(256, 32, 1) K2(128, 0, 1)
}
"""
import os
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
ext = load_inline("wgtp", cpp_sources="void run(torch::Tensor out, int64_t N, int64_t rs, int64_t nwg, int64_t dec, int64_t iters);", cuda_sources=SRC,
                  functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(1024, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for (N, rs, dec) in [(128, 1, 16), (128, 11, 0), (128, 11, 16), (128, 12, 16), (128, 11, 32), (256, 11, 16), (256, 11, 32)]:
    for nwg in (1, 2):
        iters = 2000
        ext.run(out, N, rs, nwg, dec, 10); torch.cuda.synchronize()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); ext.run(out, N, rs, nwg, dec, iters); b.record(); torch.cuda.synchronize()
        us = a.elapsed_time(b) * 1e3
        flops = 132 * nwg * iters * 4 * 2 * 64 * N * 16
        cyc = us * 1.98e3 / iters   # approx cycles per iteration (4 wgmma) at 1.98 GHz
        print(f"N={N} {'RS' if rs == 1 else ('SS' if rs == 0 else f'RS-dbuf-wait{rs - 10}')} dec={dec} nwg={nwg}: {flops / us / 1e6:.0f} TFLOPS, ~{cyc:.0f} cyc per 4 wgmma per WG", flush=True)
