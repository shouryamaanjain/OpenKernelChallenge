# Does the shared-memory carveout reconfiguration after an L2-flush kernel cost launch time? Time graph replays of a
# trivial kernel with 0 / 64 KB / 200 KB dynamic smem (and carveout attributes), each replay right after a flush
# (torch sum over 256 MB) on the same stream, events around the replay only.
import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void triv(float* o, int n) { extern __shared__ float s[]; if (threadIdx.x == 0 && blockIdx.x == 0 && n < 0) o[0] = s[0]; }
void launch(torch::Tensor o, int64_t smem, int64_t carve, int64_t grid) {
  static bool once[8] = {};
  if (smem > 48 * 1024) cudaFuncSetAttribute(triv, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (carve >= 0) cudaFuncSetAttribute(triv, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve);
  triv<<<(int)grid, 128, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>(o.data_ptr<float>(), 1);
}
'''
cpp = "void launch(torch::Tensor o, int64_t smem, int64_t carve, int64_t grid);"
ext = load_inline("carve_t", cpp_sources=cpp, cuda_sources=src, functions=["launch"], verbose=False)
o = torch.zeros(4, device="cuda")
buf = torch.ones(64 * 1024 * 1024, device="cuda")   # 256 MB
def flush(): return buf.sum()
res = {}
cfgs = [("smem0", 0, -1), ("smem64K", 65536, -1), ("smem200K", 204800, -1), ("smem0 carve0", 0, 0), ("smem200K carve100", 204800, 100)]
graphs = {}
for name, sm, cv in cfgs:
    ext.launch(o, sm, cv, 132); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g):
            ext.launch(o, sm, cv, 132)
    graphs[name] = g
torch.cuda.synchronize()
import statistics
for rnd in range(3):
    for name, g in graphs.items():
        ts = []
        for i in range(60):
            flush()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); b.synchronize()
            ts.append(a.elapsed_time(b) * 1e3)
        res.setdefault(name, []).append(statistics.median(ts))
for name in graphs:
    print(f"{name:20s} after flush: " + " ".join(f"{t:.2f}" for t in res[name]) + " us")
# without flush
for name, g in graphs.items():
    ts = []
    for i in range(60):
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    print(f"{name:20s} no flush:    {statistics.median(ts):.2f} us")
