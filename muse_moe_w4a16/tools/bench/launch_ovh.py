"""Launch-overhead probe: event time of graph replays (after an L2 flush) for trivial kernels with different
launch configurations (grid, threads, dynamic smem), with per-CTA globaltimer start/end stamps."""
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void k_stamp(unsigned long long* tr, int spin_ns) {
  extern __shared__ char sm[];
  unsigned long long t0 = gtime();
  if (spin_ns > 0) { while (gtime() - t0 < (unsigned long long)spin_ns) {} }
  __syncthreads();
  if (threadIdx.x == 0) { tr[blockIdx.x * 2] = t0; tr[blockIdx.x * 2 + 1] = gtime(); }
}
void run(torch::Tensor tr, int grid, int threads, int smem, int spin_ns) {
  static int last = -1;
  if (smem != last) { cudaFuncSetAttribute(k_stamp, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); last = smem; }
  k_stamp<<<grid, threads, smem, at::cuda::getCurrentCUDAStream()>>>((unsigned long long*)tr.data_ptr(), spin_ns);
}
"""
CPP = "void run(torch::Tensor tr, int grid, int threads, int smem, int spin_ns);"
mod = load_inline("launch_ovh_probe", CPP, cuda_sources=[SRC.replace("#include <torch/extension.h>", "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>")],
                  functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)

flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")
tr = torch.zeros(132 * 2, dtype=torch.int64, device="cuda")

def measure(grid, threads, smem, spin_ns, reps=30):
    mod.run(tr, grid, threads, smem, spin_ns); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mod.run(tr, grid, threads, smem, spin_ns)
    evs, spans = [], []
    for _ in range(reps):
        flush.sum()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        torch.cuda.synchronize()
        evs.append(a.elapsed_time(b) * 1e3)
        t = tr.view(132, 2)[:grid].cpu()
        spans.append((t[:, 1].max() - t[:, 0].min()).item() / 1000.0)
    evs.sort(); spans.sort()
    return evs[len(evs) // 2], spans[len(spans) // 2], (tr.view(132,2)[:grid,0].max()-tr.view(132,2)[:grid,0].min()).item()/1000

for (grid, threads, smem, spin) in [(1, 32, 0, 0), (132, 384, 0, 0), (132, 384, 100 * 1024, 0), (132, 384, 200 * 1024, 0),
                                    (132, 384, 227 * 1024, 0), (132, 384, 200 * 1024, 20000), (1, 32, 0, 20000)]:
    ev, span, skew = measure(grid, threads, smem, spin)
    print(f"grid {grid:3d} thr {threads:3d} smem {smem//1024:3d}KB spin {spin/1000:4.0f}us: ev {ev:6.2f} us  in-kernel span {span:6.2f}  start skew {skew:5.2f}  ev-span {ev-span:5.2f}")
