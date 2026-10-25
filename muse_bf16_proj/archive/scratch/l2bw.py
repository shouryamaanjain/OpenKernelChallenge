import statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <stdint.h>
// every CTA reads the same L2-resident buffer (xbytes) `passes` times, warps strided
__global__ void __launch_bounds__(512) l2read(const uint4* __restrict__ src, int n16, int passes, uint32_t* out) {
  uint32_t acc = 0;
  for (int p = 0; p < passes; p++) {
    int start = (blockIdx.x * 37 + p * 101) % n16;  // decorrelate CTAs
    for (int i = threadIdx.x; i < n16; i += blockDim.x * 4) {
      uint4 v[4];
#pragma unroll
      for (int u = 0; u < 4; u++) {
        int j = i + u * blockDim.x; j = j < n16 ? j : i;
        int jj = j + start; jj = jj >= n16 ? jj - n16 : jj;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(src + jj));
      }
#pragma unroll
      for (int u = 0; u < 4; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
  }
  if (acc == 0x12345678u) out[0] = acc;
}
int max_clusters(int64_t cs, int64_t smem) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(132 * 4, 1, 1); cfg.blockDim = dim3(256, 1, 1); cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension; attr[0].val.clusterDim.x = cs; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaFuncSetAttribute((void*)l2read, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (cs > 8) cudaFuncSetAttribute((void*)l2read, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  int n = -1; cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)l2read, &cfg);
  if (e != cudaSuccess) return -int(e);
  return n;
}
void run(torch::Tensor src, int64_t nbytes, int64_t passes, int64_t grid, torch::Tensor out) {
  l2read<<<grid, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), nbytes / 16, passes, (uint32_t*)out.data_ptr());
}
"""
CPP = "void run(torch::Tensor src, int64_t nbytes, int64_t passes, int64_t grid, torch::Tensor out); int max_clusters(int64_t cs, int64_t smem);"
ext = load_inline("l2bw", cpp_sources=CPP, cuda_sources=SRC, functions=["run", "max_clusters"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
for cs in [1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 16]:
    print("cluster", cs, "max active clusters (smem 200KB):", ext.max_clusters(cs, 200 * 1024), " (smem 0):", ext.max_clusters(cs, 0))
buf = torch.randint(0, 255, (4 << 20,), dtype=torch.uint8, device="cuda")
out = torch.zeros(4, dtype=torch.int32, device="cuda")
def tm(fn, reps=30):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); ts.append((a, b))
    torch.cuda.synchronize()
    return statistics.median(a.elapsed_time(b) * 1e3 for a, b in ts)
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for xb in [128 << 10, 512 << 10, 2 << 20]:
        for passes in [4, 16]:
            t = tm(lambda: ext.run(buf, xb, passes, 132, out))
            tot = 132 * passes * xb
            print(f"x {xb>>10} KB passes {passes}: {t:.1f} us, L2->SM {tot/t/1e6:.2f} TB/s")
