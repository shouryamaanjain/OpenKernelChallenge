import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void empty_k(int* p) { if (p && threadIdx.x == 12345) p[0] = 1; }
void launch(int64_t grid, int64_t block, int64_t cl, int64_t smem, torch::Tensor t) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3(block, 1, 1);
  cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cl; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cl > 0 ? 1 : 0;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(empty_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 227 * 1024);
               cudaFuncSetAttribute(empty_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  cudaLaunchKernelEx(&cfg, empty_k, (int*)t.data_ptr());
}
'''
m = load_inline("lt_mod", cpp_sources="void launch(int64_t grid, int64_t block, int64_t cl, int64_t smem, torch::Tensor t);",
                cuda_sources=src, functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
t = torch.zeros(4, dtype=torch.int32, device="cuda")
flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
def graph_of(n, cfg):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(2): [m.launch(*cfg, t) for _ in range(n)]
        torch.cuda.synchronize()
        with torch.cuda.graph(g, stream=s):
            for _ in range(n): m.launch(*cfg, t)
    return g
def tm(g, reps=400, fl=False):
    st = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]; en = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ts = []
    for i in range(reps):
        if fl: flush.zero_()
        st[i].record(); g.replay(); en[i].record()
    torch.cuda.synchronize()
    ts = sorted(st[i].elapsed_time(en[i]) * 1000 for i in range(reps))
    return ts[len(ts) // 2]
cfgs = {"plain32x256": (32, 256, 0, 0), "cl16_32x256": (32, 256, 16, 0), "plain32_smem200K": (32, 256, 0, 200 << 10),
        "cl16_smem200K": (32, 256, 16, 200 << 10), "cl4_120x512_smem200K": (120, 512, 4, 200 << 10),
        "cl2_128x640_smem225K": (128, 640, 2, 225 << 10), "cl16_224x128_smem100K": (224, 128, 16, 100 << 10)}
for fl in (False, True):
    for name, cfg in cfgs.items():
        g1 = graph_of(1, cfg); g2 = graph_of(2, cfg)
        a = [tm(g1, fl=fl) for _ in range(3)]; b = [tm(g2, fl=fl) for _ in range(3)]
        print(f"flush={fl} {name:24s} one {min(a):6.2f} two {min(b):6.2f} incr {min(b)-min(a):5.2f} us")
