# Graph-replay cost of empty kernels with different launch configurations (cold L2 before each replay).
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void k_empty(int* out) { extern __shared__ int sm[]; if (threadIdx.x == 0 && blockIdx.x == 0 && out[0] == 12345) out[1] = sm[0]; }
void run(torch::Tensor out, int64_t grid, int64_t threads, int64_t cluster, int64_t smem) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(k_empty, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(k_empty, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid, 1, 1); cfg.blockDim = dim3((unsigned)threads, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (unsigned)cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cluster > 1 ? 1 : 0;
  cudaLaunchKernelEx(&cfg, k_empty, out.data_ptr<int>());
}
'''
m = load_inline("launch_cfg_v1", cpp_sources="void run(torch::Tensor out, int64_t grid, int64_t threads, int64_t cluster, int64_t smem);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(4, dtype=torch.int32, device="cuda")
flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
cfgs = [("1x32", 1, 32, 1, 0), ("16x128 c16 75KB", 16, 128, 16, 75000), ("224x128 c16 75KB", 224, 128, 16, 75000),
        ("24x512 c12 90KB", 24, 512, 12, 90000), ("120x512 c4 120KB", 120, 512, 4, 120000), ("128x640 c2 225KB", 128, 640, 2, 225000),
        ("128x640 c1 225KB", 128, 640, 1, 225000), ("132x32 c1 0", 132, 32, 1, 0), ("16x128 c1 75KB", 16, 128, 1, 75000)]
gs = [graph(lambda c=c: m.run(out, c[1], c[2], c[3], c[4])) for c in cfgs]
ts = [[] for _ in gs]
for rep in range(200):
    for k, g in enumerate(gs):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts[k].append(a.elapsed_time(b) * 1e3)
base = statistics.median(ts[0])
for c, t in zip(cfgs, ts):
    print(f"{c[0]:22s} median {statistics.median(t):6.2f} us  (+{statistics.median(t) - base:5.2f} vs 1x32)")
