# Where does a cluster barrier's ~0.9 us go? In-kernel globaltimer stamps per CTA: entry, after 1st barrier, after 2nd.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void k_stamp(unsigned long long* out, int nbar) {
  extern __shared__ int sm[];
  unsigned long long t0 = gt(), t1 = 0, t2 = 0, t3 = 0;
  if (nbar >= 1) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  t1 = gt();
  if (nbar >= 2) {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
  }
  t2 = gt();
  if (nbar >= 3) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
  }
  t3 = gt();
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4 + 0] = t0; out[blockIdx.x * 4 + 1] = t1; out[blockIdx.x * 4 + 2] = t2; out[blockIdx.x * 4 + 3] = t3;
  }
  if (threadIdx.x == 9999) sm[0] = 1;
}
void run(torch::Tensor t, int64_t grid, int64_t block, int64_t smem, int64_t cluster, int64_t nbar) {
  auto* p = reinterpret_cast<unsigned long long*>(t.data_ptr<int64_t>());
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1); cfg.blockDim = dim3(block, 1, 1); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cluster; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = cluster > 0 ? 1 : 0;
  cudaFuncSetAttribute(k_stamp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(k_stamp, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchKernelEx(&cfg, k_stamp, p, (int)nbar);
}
"""
cpp = "void run(torch::Tensor t, int64_t grid, int64_t block, int64_t smem, int64_t cluster, int64_t nbar);"
mod = load_inline("cluster_bar_v1", cpp_sources=cpp, cuda_sources=src, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
flush = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device="cuda")

def graph_of(c, buf):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): mod.run(buf, *c)
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g): mod.run(buf, *c)
    return g

def run(c, reps=100):
    buf = torch.zeros(c[0] * 4, dtype=torch.int64, device="cuda")
    g = graph_of(c, buf)
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    ts, skew, b1, b2, b3 = [], [], [], [], []
    for _ in range(reps):
        flush.add_(1.0)
        e0.record(); g.replay(); e1.record(); e1.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000)
        a = buf.view(-1, 4).cpu().double()
        t0 = a[:, 0]
        skew.append(float(t0.max() - t0.min()))
        b1.append(float((a[:, 1] - a[:, 0]).max())); b2.append(float((a[:, 2] - a[:, 1]).max())); b3.append(float((a[:, 3] - a[:, 2]).max()))
    med = lambda x: sorted(x)[len(x) // 2]
    return med(ts), med(skew), med(b1), med(b2), med(b3)

print(f"{'config':40s} {'replay':>7s} {'skew':>6s} {'bar1':>6s} {'bar2':>6s} {'bar3':>6s}  (ns, max over CTAs)")
for c in [(16, 512, 200 * 1024, 16, 0), (16, 512, 200 * 1024, 16, 1), (16, 512, 200 * 1024, 16, 2), (16, 512, 200 * 1024, 16, 3),
          (16, 512, 200 * 1024, 0, 0), (16, 512, 200 * 1024, 8, 3), (16, 512, 200 * 1024, 4, 3), (16, 512, 200 * 1024, 2, 3),
          (264, 512, 100 * 1024, 2, 3), (224, 512, 100 * 1024, 16, 3), (32, 640, 200 * 1024, 16, 3), (16, 128, 200 * 1024, 16, 3)]:
    r = run(c)
    print(f"grid {c[0]:3d} blk {c[1]:3d} smem {c[2]//1024:3d}K cl {c[3]:2d} nbar {c[4]}   {r[0]:7.2f} {r[1]:6.0f} {r[2]:6.0f} {r[3]:6.0f} {r[4]:6.0f}")
