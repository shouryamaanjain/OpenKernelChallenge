# Graph-replay cost of an (almost) empty kernel vs launch shape: grid, block, dynamic smem, cluster attribute.
# Each config: CUDA graph with one kernel node; median over 2000 replays of (event-timed batch of 1 replay) minus the
# empty graph. Also with a 256 MB "flush" read before each replay like the judge (cold L2).
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void k0(int* p) { if (p && threadIdx.x == 0 && blockIdx.x == 0) p[0] += 1; }
void run(torch::Tensor t, int64_t grid, int64_t block, int64_t smem, int64_t cl) {
  auto st = at::cuda::getCurrentCUDAStream();
  int* p = t.data_ptr<int>();
  if (smem > 48 * 1024) { cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); }
  if (cl == 0) { k0<<<(unsigned)grid, (unsigned)block, (size_t)smem, st>>>(p); return; }
  cudaLaunchConfig_t lc = {}; lc.gridDim = dim3((unsigned)grid); lc.blockDim = dim3((unsigned)block); lc.dynamicSmemBytes = smem; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (unsigned)cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (smem > 48 * 1024) cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaLaunchKernelEx(&lc, k0, p);
}
'''
m = load_inline("launchov1", cpp_sources="void run(torch::Tensor t, int64_t grid, int64_t block, int64_t smem, int64_t cl);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode", "arch=compute_90a,code=sm_90a"], verbose=False)
t = torch.zeros(16, dtype=torch.int32, device='cuda')
flush = torch.empty(256 << 20, dtype=torch.uint8, device='cuda')
def mkgraph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def timeit(g, cold, reps=600):
    ts = []
    for i in range(reps):
        if cold: flush.add_(1) if False else flush.fill_(i & 255)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    return statistics.median(ts)
empty = mkgraph(lambda: None)
cfgs = [(1, 32, 0, 0), (132, 512, 0, 0), (144, 512, 0, 0), (256, 256, 0, 0), (512, 256, 0, 0), (128, 384, 200 * 1024, 0),
        (132, 512, 40 * 1024, 0), (128, 384, 200 * 1024, 2), (132, 512, 0, 2), (128, 384, 0, 4)]
for cold in (False, True):
    base = timeit(empty, cold)
    print(f"cold={cold}: empty graph {base:.2f} us", flush=True)
    for (gr, bl, sm, cl) in cfgs:
        g = mkgraph(lambda gr=gr, bl=bl, sm=sm, cl=cl: m.run(t, gr, bl, sm, cl))
        print(f"  grid {gr:4d} block {bl:4d} smem {sm // 1024:4d}K cluster {cl}: +{timeit(g, cold) - base:.2f} us", flush=True)
        del g
