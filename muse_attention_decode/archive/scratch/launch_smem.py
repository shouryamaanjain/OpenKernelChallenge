# Launch latency vs dynamic shared memory size / cluster size, after an L2-flushing reduction (judge-like).
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void empty_k(float* x) { extern __shared__ float sm[]; if (threadIdx.x == 0 && blockIdx.x == 0) x[0] += 1.f; }
void run_empty(torch::Tensor x, int64_t g, int64_t t, int64_t c, int64_t smem) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(g, 1, 1); cfg.blockDim = dim3(t, 1, 1); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = c > 0 ? c : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = c > 0 ? 1 : 0;
  cudaFuncSetAttribute(empty_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaFuncSetAttribute(empty_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448);
  cudaLaunchKernelEx(&cfg, empty_k, x.data_ptr<float>());
}
"""
m = load_inline("launch_smem1", cpp_sources="void run_empty(torch::Tensor x, int64_t g, int64_t t, int64_t c, int64_t smem);",
                cuda_sources=src, functions=["run_empty"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
dev = "cuda"
flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
x = torch.zeros(4, device=dev)
def graph(fn):
    st = torch.cuda.Stream(); st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(st); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
xb = torch.zeros(1, device=dev)
gb = graph(lambda: xb.add_(1))
cfgs = []
for (g, t, c) in [(16, 256, 16), (16, 256, 0), (132, 512, 0), (120, 512, 4), (224, 128, 16)]:
    for smem in (0, 48 << 10, 100 << 10, 160 << 10, 200 << 10, 227 << 10):
        cfgs.append((g, t, c, smem))
gs = [graph(lambda c=c: m.run_empty(x, *c)) for c in cfgs]
ts = [[] for _ in gs]; tb = []
for rep in range(40):
    for k, g in enumerate(gs + [gb]):
        flush.sum()
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        (ts[k] if k < len(gs) else tb).append(e0.elapsed_time(e1) * 1e3)
base = statistics.median(tb)
print(f"base graph (x.add_) {base:.2f} us")
for c, t in zip(cfgs, ts):
    print(f"grid {c[0]:4d} block {c[1]:4d} cluster {c[2]:2d} smem {c[3] >> 10:4d} KB: {statistics.median(t) - base:6.2f} us over base")
