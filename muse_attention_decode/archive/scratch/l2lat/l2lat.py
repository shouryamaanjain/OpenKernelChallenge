import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
// mode 0: ldcg (strong), 1: plain weak, 2: ld.relaxed.gpu, 3: volatile
template <int MODE>
__device__ __forceinline__ float4 ld4(const float4* p) {
  if (MODE == 0) return __ldcg(p);
  if (MODE == 1) return *p;
  float4 v;
  if (MODE == 2) asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  else asm volatile("ld.volatile.global.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
template <int MODE>
__global__ void k(float* buf, int* ctr, long long* out, int nwr, int nld, size_t stride) {
  // phase 1: every CTA writes its 16 KB slice
  float4* b4 = reinterpret_cast<float4*>(buf);
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) b4[(size_t)blockIdx.x * 1024 + i] = make_float4(blockIdx.x, i, 1.f, 2.f);
  __threadfence();
  __syncthreads();
  __shared__ int last;
  if (threadIdx.x == 0) { int o = atomicAdd(ctr, 1); last = (o == gridDim.x - 1); if (last) *ctr = 0; }
  __syncthreads();
  if (!last) return;
  __threadfence();
  float acc = 0.f;
  for (int rep = 0; rep < 4; rep++) {
    __syncthreads();
    long long t0 = gtime();
    long long c0 = clock64();
    float4 v[16];
    #pragma unroll
    for (int u = 0; u < 16; u++) v[u] = ld4<MODE>(b4 + (size_t)((u * 7 + rep) % gridDim.x) * 1024 + (threadIdx.x & 1023));
    #pragma unroll
    for (int u = 0; u < 16; u++) acc += v[u].x + v[u].y * v[u].z;
    long long c1 = clock64();
    __syncthreads();
    long long t1 = gtime();
    if (threadIdx.x == 0) { out[rep * 2] = t1 - t0; out[rep * 2 + 1] = c1 - c0; }
  }
  if (acc == 1234.f) out[15] = 1;
}
void run(torch::Tensor buf, torch::Tensor ctr, torch::Tensor out, int64_t mode, int64_t grid, int64_t threads) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (mode == 0) k<0><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()), 0, 0, 0);
  if (mode == 1) k<1><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()), 0, 0, 0);
  if (mode == 2) k<2><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()), 0, 0, 0);
  if (mode == 3) k<3><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()), 0, 0, 0);
}
"""
m = load_inline("l2lat2", cpp_sources="void run(torch::Tensor buf, torch::Tensor ctr, torch::Tensor out, int64_t mode, int64_t grid, int64_t threads);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
grid = 120
buf = torch.zeros(grid * 1024 * 4, device="cuda")
ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
out = torch.zeros(16, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, device="cuda")
for mode in range(4):
    for threads in (128, 512):
        res = []
        for r in range(5):
            flush.sum(); torch.cuda.synchronize()
            m.run(buf, ctr, out, mode, grid, threads); torch.cuda.synchronize()
            res.append(out[:8].tolist())
        med = [sorted(x[i] for x in res)[2] for i in range(8)]
        print(f"mode {mode} threads {threads}: per rep (ns, clk):", [(med[2*i], med[2*i+1]) for i in range(4)])
