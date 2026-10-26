# Fixed per-launch cost under CUDA-graph replay (cold L2 as the judge): empty kernels of various launch shapes and a
# tiny-load kernel, relative to a 1-CTA kernel (what the judge's fixed-cost subtraction removes).
import statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__global__ void k_empty(float* o) { if (threadIdx.x == 0 && blockIdx.x == 0 && o[0] == 12345.f) o[1] = 1.f; }
__global__ void k_smem(float* o) { extern __shared__ float sm[]; if (threadIdx.x == 0) sm[0] = o[0]; __syncthreads(); if (threadIdx.x == 0 && blockIdx.x == 0 && sm[0] == 12345.f) o[1] = 1.f; }
// each CTA reads `per` bytes (16 B per thread per step) and writes one value
__global__ void k_load(const uint4* __restrict__ src, float* o, int per16) {
  const uint4* p = src + (size_t)blockIdx.x * per16;
  uint32_t a = 0;
  for (int i = threadIdx.x; i < per16; i += blockDim.x) { uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p + i)); a ^= v.x ^ v.w; }
  if (a == 0x12345678u) o[blockIdx.x] = 1.f;
}
void run(int64_t mode, int64_t grid, int64_t block, int64_t smem, int64_t per, torch::Tensor src, torch::Tensor o) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (mode == 0) { k_empty<<<grid, block, 0, st>>>(o.data_ptr<float>()); return; }
  if (mode == 1) { cudaFuncSetAttribute(k_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
                   k_smem<<<grid, block, smem, st>>>(o.data_ptr<float>()); return; }
  if (mode == 2) { k_load<<<grid, block, 0, st>>>((const uint4*)src.data_ptr(), o.data_ptr<float>(), (int)(per / 16)); return; }
  if (mode == 3) {   // cluster launch (2) of the smem kernel
    cudaFuncSetAttribute(k_smem, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, k_smem, o.data_ptr<float>()); return; }
}
"""
ext = load_inline("ovh1", cpp_sources="void run(int64_t mode, int64_t grid, int64_t block, int64_t smem, int64_t per, torch::Tensor src, torch::Tensor o);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
src = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device='cuda')
o = torch.zeros(4096, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
cases = [("1 CTA x 32", 0, 1, 32, 0, 0), ("132 x 128", 0, 132, 128, 0, 0), ("132 x 512", 0, 132, 512, 0, 0), ("132 x 1024", 0, 132, 1024, 0, 0),
         ("264 x 256", 0, 264, 256, 0, 0), ("576 x 128", 0, 576, 128, 0, 0), ("128 x 1024", 0, 128, 1024, 0, 0),
         ("132 x 512 smem 64K", 1, 132, 512, 65536, 0), ("132 x 512 smem 200K", 1, 132, 512, 200 * 1024, 0),
         ("128 x 320 smem 210K", 1, 128, 320, 210 * 1024, 0), ("128 x 320 smem 210K cl2", 3, 128, 320, 210 * 1024, 0),
         ("132 x 512 load 8KB/CTA", 2, 132, 512, 0, 8192), ("132 x 512 load 64KB/CTA", 2, 132, 512, 0, 65536),
         ("132 x 512 load 256KB/CTA", 2, 132, 512, 0, 262144)]
gs = [graph(lambda c=c: ext.run(c[1], c[2], c[3], c[4], c[5], src, o)) for c in cases]
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    ev = [[] for _ in gs]
    for r in range(41):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
ts = [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
for c, t in zip(cases, ts):
    print(f"{c[0]:28s} {t:6.2f} us  (+{t - ts[0]:5.2f} over 1 CTA)", flush=True)
