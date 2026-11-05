# d1s-class floor (local H100): gather the 2048-row window's K and V rows (2 x 2048 x 128 B = 512 KB, random page-size-1 slots)
# with maximal memory-level parallelism (one 16 B load per thread, 128 CTAs x 256 threads = 32K loads, all in flight), then reduce.
# A: no cluster, per-CTA reduce + global atomicAdd.  B: 16-CTA clusters, DSMEM reduce to rank 0 + one atomic per cluster.
# Timing: graphs of 1 and 9 chained kernels (disjoint windows -> cold), per kernel = (t9 - t1) / 8.
import fcntl, statistics
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__device__ __forceinline__ float gather1(const uint4* K, const uint4* V, const int* idx) {
  // global thread g: row = g / 16, part = g % 16 (8 x 16 B of K, then 8 x 16 B of V)
  const int g = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = g >> 4, part = g & 15;
  const int s = __ldg(idx + row);
  const uint4 v = part < 8 ? __ldcs(K + (size_t)s * 8 + part) : __ldcs(V + (size_t)s * 8 + (part - 8));
  return __uint_as_float((v.x ^ v.y ^ v.z ^ v.w) & 0x3f7fffffu);
}
__device__ __forceinline__ float block_sum(float a, float* red) {
  for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = a;
  __syncthreads();
  float t = 0.f;
  if (threadIdx.x == 0) for (int w = 0; w < (int)(blockDim.x >> 5); w++) t += red[w];
  return t;
}
__global__ void k_empty(float* out) { if (threadIdx.x == 0 && blockIdx.x == 0) out[0] += 0.f; }
__global__ void k_plain(const uint4* __restrict__ K, const uint4* __restrict__ V, const int* __restrict__ idx, float* __restrict__ out) {
  __shared__ float red[8];
  const float t = block_sum(gather1(K, V, idx), red);
  if (threadIdx.x == 0) atomicAdd(out, t);
}
__global__ void __cluster_dims__(16, 1, 1) k_clus(const uint4* __restrict__ K, const uint4* __restrict__ V, const int* __restrict__ idx, float* __restrict__ out) {
  __shared__ float red[8];
  cg::cluster_group cl = cg::this_cluster();
  const float t = block_sum(gather1(K, V, idx), red);
  if (threadIdx.x == 0) red[0] = t;
  cl.sync();
  if (threadIdx.x == 0 && cl.block_rank() != 0) atomicAdd(cl.map_shared_rank(red, 0), t);
  cl.sync();
  if (threadIdx.x == 0 && cl.block_rank() == 0) atomicAdd(out, red[0]);
}
void launch(int64_t kind, torch::Tensor K, torch::Tensor V, torch::Tensor idx, torch::Tensor out) {
  static bool init = false; if (!init) { cudaFuncSetAttribute(k_clus, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  auto st = at::cuda::getCurrentCUDAStream();
  const uint4* k = (const uint4*)K.data_ptr(); const uint4* v = (const uint4*)V.data_ptr();
  if (kind == 0) k_empty<<<1, 32, 0, st>>>(out.data_ptr<float>());
  else if (kind == 1) k_plain<<<128, 256, 0, st>>>(k, v, idx.data_ptr<int>(), out.data_ptr<float>());
  else k_clus<<<128, 256, 0, st>>>(k, v, idx.data_ptr<int>(), out.data_ptr<float>());
}
"""
CPP = "void launch(int64_t kind, torch::Tensor K, torch::Tensor V, torch::Tensor idx, torch::Tensor out);"
m = load_inline("atst_latfloor2_v1", cpp_sources=CPP, cuda_sources=SRC, functions=["launch"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])
dev = "cuda"
total = 86002
g = torch.Generator(device=dev).manual_seed(7)
K = torch.randint(0, 255, (total, 128), dtype=torch.uint8, device=dev, generator=g)
V = torch.randint(0, 255, (total, 128), dtype=torch.uint8, device=dev, generator=g)
perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
idxs = [perm[j * 2048:(j + 1) * 2048].contiguous() for j in range(9)]
out = torch.zeros(4, device=dev)
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
def graph(kind, n):
    s_ = torch.cuda.Stream()
    with torch.cuda.stream(s_):
        for j in range(n): m.launch(kind, K, V, idxs[j], out)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for j in range(n): m.launch(kind, K, V, idxs[j], out)
    return gr
names = {0: "empty", 1: "plain128_atomic", 2: "cluster16_dsmem"}
gs = {(k, n): graph(k, n) for k in names for n in (1, 9)}
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
res = {k: [] for k in gs}
a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for rep in range(150):
    for k, gr in gs.items():
        flush.add_(1); torch.cuda.synchronize()
        a.record(); gr.replay(); b.record(); b.synchronize()
        res[k].append(a.elapsed_time(b) * 1e3)
med = {k: statistics.median(v) for k, v in res.items()}
for k, nm in names.items():
    print(f"{nm:18s} 1x {med[(k, 1)]:6.2f}  9x {med[(k, 9)]:6.2f}  -> per chained kernel {(med[(k, 9)] - med[(k, 1)]) / 8:5.2f} us")
