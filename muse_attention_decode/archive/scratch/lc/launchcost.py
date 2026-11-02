# Launch-property cost of a one-kernel CUDA graph replay (judge-style timing: flush, events around one replay).
# Variants differ only in launch properties (cluster dims, dynamic smem, param size, grid). usage: launchcost.py [reps]
import os, sys, statistics, torch
sys.path.insert(0, "/work/harness")
from run import flush_l2
from torch.utils.cpp_extension import load_inline
CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
struct Big { long long v[120]; };
__global__ void k0(float* out) { if (threadIdx.x == 0) out[blockIdx.x] = 1.f; }
__global__ void kbig(float* out, Big b) { if (threadIdx.x == 0) out[blockIdx.x] = (float)b.v[blockIdx.x & 63]; }
extern __shared__ char dsm[];
__global__ void ksm(float* out) { if (threadIdx.x == 0) { dsm[0] = 1; out[blockIdx.x] = dsm[0]; } }
void launch(torch::Tensor out, int64_t kind, int64_t grid, int64_t block, int64_t cluster, int64_t smem) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3(block, 1, 1);
  cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1]; int na = 0;
  if (cluster > 1) {
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; na = 1;
  }
  cfg.attrs = at; cfg.numAttrs = na;
  float* o = out.data_ptr<float>();
  if (kind == 0) {
    cudaFuncSetAttribute(k0, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, k0, o);
  } else if (kind == 1) {
    cudaFuncSetAttribute(ksm, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    cudaFuncSetAttribute(ksm, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, ksm, o);
  } else {
    Big b; for (int i = 0; i < 120; i++) b.v[i] = i;
    cudaFuncSetAttribute(kbig, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaLaunchKernelEx(&cfg, kbig, o, b);
  }
}
"""
CPP = "void launch(torch::Tensor out, int64_t kind, int64_t grid, int64_t block, int64_t cluster, int64_t smem);"
mod = load_inline("lc_launchcost_v1", cpp_sources=CPP, cuda_sources=CUDA, functions=["launch"], verbose=False,
                  extra_cuda_cflags=["-O3", "-arch=sm_90a"])
if os.environ.get("BUILD_ONLY"):
    print("built"); sys.exit(0)
out = torch.zeros(4096, device="cuda")
V = [("plain32", 0, 32, 256, 1, 0), ("clu16", 0, 32, 256, 16, 0), ("sm74", 1, 32, 256, 1, 75920),
     ("clu16sm74", 1, 32, 256, 16, 75920), ("big960", 2, 32, 256, 1, 0), ("big960clu16", 2, 32, 256, 16, 0),
     ("plain264x384", 0, 264, 384, 1, 0), ("clu8x264sm100", 1, 264, 384, 8, 100 * 1024),
     ("clu16x224sm100", 1, 224, 384, 16, 100 * 1024), ("plain32dup", 0, 32, 256, 1, 0)]
graphs = []
for name, kind, grid, block, cl, sm in V:
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): mod.launch(out, kind, grid, block, cl, sm)
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): mod.launch(out, kind, grid, block, cl, sm)
    torch.cuda.synchronize()
    graphs.append(g)
x = torch.zeros(1, device="cuda")
gt = torch.cuda.CUDAGraph()
with torch.cuda.graph(gt): x.add_(1)
graphs.append(gt); V.append(("tiny_add",))
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ev = [[] for _ in graphs]
for r in range(reps):
    order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
    for i in order:
        flush_l2()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); graphs[i].replay(); b.record()
        ev[i].append((a, b))
torch.cuda.synchronize()
med = [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
for v, m in zip(V, med):
    print(f"{v[0]:18s} e2e median {m:6.2f} us   vs plain32 {m - med[0]:+6.2f}")
