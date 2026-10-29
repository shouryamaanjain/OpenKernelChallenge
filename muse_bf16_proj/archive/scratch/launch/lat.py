# Launch-latency anatomy, judge style: 256 MB flush read outside the timed region, then one graph replay of a trivial
# kernel with a given dynamic smem / grid / cluster / carveout; t = event time of the replay. usage: python lat.py
import torch, statistics
from torch.utils.cpp_extension import load_inline
SRC = r'''
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/types.h>
__global__ void triv_k(int* p) { extern __shared__ int sm[]; if (threadIdx.x == 0 && blockIdx.x == 0 && p[0] == 12345) { sm[0] = 1; p[1] = sm[0]; } }
__global__ void __cluster_dims__(2, 1, 1) triv_c2(int* p) { extern __shared__ int sm[]; if (threadIdx.x == 0 && blockIdx.x == 0 && p[0] == 12345) { sm[0] = 1; p[1] = sm[0]; } }
void launch(torch::Tensor p, int64_t grid, int64_t thr, int64_t smem, int64_t cluster, int64_t carve) {
  cudaFuncSetAttribute(triv_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
  cudaFuncSetAttribute(triv_c2, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
  if (carve >= 0) { cudaFuncSetAttribute(triv_k, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve);
                    cudaFuncSetAttribute(triv_c2, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve); }
  if (cluster == 2) triv_c2<<<grid, thr, smem>>>((int*)p.data_ptr());
  else if (cluster == 1) {
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(grid); cfg.blockDim = dim3(thr); cfg.dynamicSmemBytes = smem;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1; cudaLaunchKernelEx(&cfg, triv_k, (int*)p.data_ptr());
  } else triv_k<<<grid, thr, smem>>>((int*)p.data_ptr());
}
'''
ext = load_inline("lat_v1", cpp_sources="void launch(torch::Tensor p, int64_t grid, int64_t thr, int64_t smem, int64_t cluster, int64_t carve);\n",
                  cuda_sources=SRC, functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
p = torch.zeros(4, dtype=torch.int32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize(); return g
cfgs = [("1 CTA 128t smem0", 1, 128, 0, 0, -1), ("132 CTA 128t smem0", 132, 128, 0, 0, -1), ("132 CTA 384t smem0", 132, 384, 0, 0, -1),
        ("132 CTA smem 48K", 132, 128, 48 << 10, 0, -1), ("132 CTA smem 100K", 132, 128, 100 << 10, 0, -1),
        ("132 CTA smem 160K", 132, 128, 160 << 10, 0, -1), ("132 CTA smem 227K", 132, 128, 227 << 10, 0, -1),
        ("132 CTA smem 0 carve100", 132, 128, 0, 0, 100), ("132 CTA smem 227K carve100", 132, 128, 227 << 10, 0, 100),
        ("132 CTA cluster-attr 1", 132, 128, 0, 1, -1), ("132 CTA cluster 2", 132, 128, 0, 2, -1),
        ("132 CTA cluster 2 smem 227K", 132, 128, 227 << 10, 2, -1), ("264 CTA smem0", 264, 128, 0, 0, -1)]
gs = [(c[0], graph(lambda c=c: ext.launch(p, c[1], c[2], c[3], c[4], c[5]))) for c in cfgs]
res = {n: [] for n, _ in gs}
for r in range(41):
    order = gs if r % 2 == 0 else list(reversed(gs))
    for n, g in order:
        FL.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        res[n].append((a, b))
torch.cuda.synchronize()
for n, _ in gs:
    print(f"{n:30s} {statistics.median(a.elapsed_time(b) * 1e3 for a, b in res[n]):6.2f} us", flush=True)
