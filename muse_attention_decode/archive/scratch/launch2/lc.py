# Launch-configuration cost: empty-body kernels with our grids/clusters/smem, graph replay after an L2 flush (local).
import torch, statistics
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void ek(int* x) { extern __shared__ int sm[]; if (x[0] == 12345) { sm[threadIdx.x] = 1; x[1] = sm[0]; } }
void run(torch::Tensor x, int64_t grid, int64_t threads, int64_t cluster, int64_t smem) {
  cudaFuncSetAttribute(ek, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(ek, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid, 1, 1); cfg.blockDim = dim3((unsigned)threads, 1, 1); cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (unsigned)cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cluster > 1 ? 1 : 0;
  cudaLaunchKernelEx(&cfg, ek, x.data_ptr<int>());
}
"""
m = load_inline("lc_probe", cpp_sources="void run(torch::Tensor x, int64_t grid, int64_t threads, int64_t cluster, int64_t smem);",
                cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
x = torch.zeros(4, dtype=torch.int32, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
cfgs = [("1x128 no smem", 1, 128, 1, 0), ("32x128", 32, 128, 1, 0), ("32x128 cl16", 32, 128, 16, 0),
        ("32x128 cl16 80KB", 32, 128, 16, 80 << 10), ("224x128 cl16 100KB", 224, 128, 16, 100 << 10),
        ("224x128 100KB", 224, 128, 1, 100 << 10), ("120x512 cl4 200KB", 120, 512, 4, 200 << 10),
        ("24x512 cl12 140KB", 24, 512, 12, 140 << 10), ("256x128 cl2 105KB", 256, 128, 2, 105 << 10)]
gs = [(n, graph(lambda g_=g_, t=t, c=c, sm=sm: m.run(x, g_, t, c, sm))) for n, g_, t, c, sm in cfgs]
res = {n: [] for n, _ in gs}
for rep in range(60):
    for n, g in (gs if rep % 2 == 0 else list(reversed(gs))):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        res[n].append(a.elapsed_time(b) * 1e3)
base = statistics.median(res["1x128 no smem"])
for n, _ in gs:
    print(f"LC {n:22s} {statistics.median(res[n]):7.2f} us  (+{statistics.median(res[n]) - base:5.2f})", flush=True)
print("DONE")
