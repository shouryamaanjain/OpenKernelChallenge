import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
template <int NLD>
__global__ void k(float* buf, int* ctr, long long* out, int write_first, int same) {
  float4* b4 = reinterpret_cast<float4*>(buf);
  if (write_first) {
    for (int i = threadIdx.x; i < 1024; i += blockDim.x) b4[(size_t)blockIdx.x * 1024 + i] = make_float4(blockIdx.x, i, 1.f, 2.f);
    __threadfence();
  }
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
    float4 v[NLD];
    #pragma unroll
    for (int u = 0; u < NLD; u++) {
      const float4* pp = b4 + (size_t)((u * 7 + (same ? 0 : rep * 3)) % gridDim.x) * 1024 + (threadIdx.x & 1023);
      asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v[u].x), "=f"(v[u].y), "=f"(v[u].z), "=f"(v[u].w) : "l"(pp));
    }
    #pragma unroll
    for (int u = 0; u < NLD; u++) asm volatile("" :: "f"(v[u].x));
    #pragma unroll
    for (int u = 0; u < NLD; u++) acc += v[u].x + v[u].y * v[u].z;
    long long c1 = clock64();
    __syncthreads();
    long long t1 = gtime();
    if (threadIdx.x == 0) { out[rep * 2] = t1 - t0; out[rep * 2 + 1] = c1 - c0; }
  }
  if (acc == 1234.f) out[15] = 1;
}
// pointer chase over L2-resident lines
__global__ void chase(const int* nxt, long long* out, int steps) {
  int i = 0;
  long long c0 = clock64();
  for (int s = 0; s < steps; s++) i = __ldcg(nxt + i);
  long long c1 = clock64();
  out[0] = c1 - c0; out[1] = i;
}
void run(torch::Tensor buf, torch::Tensor ctr, torch::Tensor out, int64_t nld, int64_t grid, int64_t threads, int64_t wf, int64_t same) {
  auto st = at::cuda::getCurrentCUDAStream();
  long long* o = reinterpret_cast<long long*>(out.data_ptr<int64_t>());
  if (nld == 1) k<1><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), o, wf, same);
  if (nld == 4) k<4><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), o, wf, same);
  if (nld == 16) k<16><<<grid, threads, 0, st>>>(buf.data_ptr<float>(), ctr.data_ptr<int>(), o, wf, same);
}
void run_chase(torch::Tensor nxt, torch::Tensor out, int64_t steps) {
  chase<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(nxt.data_ptr<int>(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()), steps);
}
"""
m = load_inline("l2lat4", cpp_sources="void run(torch::Tensor buf, torch::Tensor ctr, torch::Tensor out, int64_t nld, int64_t grid, int64_t threads, int64_t wf, int64_t same);\nvoid run_chase(torch::Tensor nxt, torch::Tensor out, int64_t steps);",
                cuda_sources=src, functions=["run", "run_chase"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
grid = 120
buf = torch.zeros(grid * 1024 * 4, device="cuda")
ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
out = torch.zeros(16, dtype=torch.int64, device="cuda")
flush = torch.ones(64 << 20, device="cuda")
for wf in (1, 0):
    for nld in (1, 4, 16):
        for threads in (32, 128, 512):
            res = []
            for r in range(5):
                flush.sum(); torch.cuda.synchronize()
                if not wf:   # warm the buffer into L2 with a separate kernel
                    buf.add_(0.0); torch.cuda.synchronize()
                m.run(buf, ctr, out, nld, grid, threads, wf, 0); torch.cuda.synchronize()
                res.append(out[:8].tolist())
            med = [sorted(x[i] for x in res)[2] for i in range(8)]
            print(f"write_in_kernel {wf} nld {nld:2d} threads {threads:3d}: per rep (ns, clk):", [(med[2*i], med[2*i+1]) for i in range(4)])
# pointer chase: 4096 lines (512 KB) random permutation, warm in L2
n = 4096
perm = torch.randperm(n)
nxt = torch.zeros(n * 32, dtype=torch.int32)
order = perm.tolist()
for a, b in zip(order, order[1:] + order[:1]):
    nxt[a * 32] = b * 32
nxt = nxt.cuda()
for warm in (0, 1):
    flush.sum(); torch.cuda.synchronize()
    if warm:
        m.run_chase(nxt, out, 4096); torch.cuda.synchronize()
    m.run_chase(nxt, out, 2000); torch.cuda.synchronize()
    print("chase warm" if warm else "chase cold", out[0].item() / 2000, "clk/step")
