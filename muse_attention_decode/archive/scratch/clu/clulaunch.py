# Graph-replay cost of a trivial kernel launched with cluster dims 1/2/4/8/16 and 16..132 CTAs.
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void triv(int* p) { if (threadIdx.x == 0 && p[0] == 12345) p[1] = blockIdx.x; }
void run(torch::Tensor t, int64_t ctas, int64_t cl, int64_t threads) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(ctas, 1, 1); cfg.blockDim = dim3(threads, 1, 1); cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cl > 0 ? 1 : 0;
  cudaFuncSetAttribute(triv, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, triv, t.data_ptr<int>());
}
'''
m = load_inline("clulaunch_v1", cpp_sources="void run(torch::Tensor t, int64_t ctas, int64_t cl, int64_t threads);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
t = torch.zeros(4, dtype=torch.int32, device="cuda")
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
flush = torch.ones(64 << 20, device="cuda")
for ctas, threads in ((16, 128), (128, 512), (132, 640)):
    for cl in (0, 1, 2, 4, 8, 16):
        if ctas % max(cl, 1): continue
        if threads > 512 and cl >= 8: pass
        g = graph(lambda: m.run(t, ctas, cl, threads))
        ts = []
        for r in range(200):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        print(f"ctas {ctas:3d} threads {threads} cluster {cl:2d}: replay median {statistics.median(ts):6.2f} us  p10 {sorted(ts)[20]:6.2f}", flush=True)
