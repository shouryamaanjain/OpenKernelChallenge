# Latency floor for a d1s-like decode step (local H100): one graph replay, cold L2, minus an empty kernel.
# work = 2 KV heads x 2048 window rows, random 128 B K and V rows (page size 1), 16-CTA clusters x 2 heads,
# each CTA reads 128 rows (one K + one V 64 B half-row per head per thread), reduces in-CTA, DSMEM-sums to rank 0, rank 0 writes.
import fcntl, statistics
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
__global__ void k_empty(float* out) { if (threadIdx.x == 0 && blockIdx.x == 0) out[0] += 0.f; }
__global__ void __cluster_dims__(16, 1, 1) k_gather(const uint4* __restrict__ K, const uint4* __restrict__ V, const int* __restrict__ idx, float* __restrict__ out, int touch) {
  __shared__ float red[4];
  cg::cluster_group cl = cg::this_cluster();
  const int head = blockIdx.y, rank = blockIdx.x, t = threadIdx.x;          // 128 threads = 128 rows
  float acc = 0.f;
  if (touch) {
    const int s = idx[rank * 128 + t];
    const uint4 k0 = __ldcs(K + (size_t)s * 8 + head * 4), k1 = __ldcs(K + (size_t)s * 8 + head * 4 + 1);
    const uint4 v0 = __ldcs(V + (size_t)s * 8 + head * 4), v1 = __ldcs(V + (size_t)s * 8 + head * 4 + 1);
    acc = __uint_as_float((k0.x ^ k1.y ^ v0.z ^ v1.w) & 0x3f7fffffu);
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if ((t & 31) == 0) red[t >> 5] = acc;
  __syncthreads();
  if (t == 0) acc = red[0] + red[1] + red[2] + red[3];
  cl.sync();
  float* r0 = cl.map_shared_rank(red, 0);
  if (t == 0 && rank != 0) atomicAdd(r0, acc);
  cl.sync();
  if (rank == 0 && t == 0) out[head] = red[0];
}
void launch_empty(torch::Tensor out) { k_empty<<<1, 32, 0, at::cuda::getCurrentCUDAStream()>>>(out.data_ptr<float>()); }
void launch_gather(torch::Tensor K, torch::Tensor V, torch::Tensor idx, torch::Tensor out, int64_t touch) {
  static bool init = false; if (!init) { cudaFuncSetAttribute(k_gather, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  k_gather<<<dim3(16, 2), 128, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)K.data_ptr(), (const uint4*)V.data_ptr(), idx.data_ptr<int>(), out.data_ptr<float>(), (int)touch);
}
"""
CPP = "void launch_empty(torch::Tensor out); void launch_gather(torch::Tensor K, torch::Tensor V, torch::Tensor idx, torch::Tensor out, int64_t touch);"
m = load_inline("atst_latfloor_v3", cpp_sources=CPP, cuda_sources=SRC, functions=["launch_empty", "launch_gather"],
                extra_cuda_cflags=["-O3", "-arch=sm_90a"])
dev = "cuda"
total = 86002  # B 1 pool (max_pages for ctx 80K agentic)
g = torch.Generator(device=dev).manual_seed(7)
K = torch.randint(0, 255, (total, 128), dtype=torch.uint8, device=dev, generator=g)
V = torch.randint(0, 255, (total, 128), dtype=torch.uint8, device=dev, generator=g)
perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
idxs = [perm[j * 2048:(j + 1) * 2048].contiguous() for j in range(9)]   # 9 disjoint windows -> no L2 reuse across chained kernels
out = torch.zeros(4, device=dev)
flush = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
def graph(fn, n):
    s_ = torch.cuda.Stream()
    with torch.cuda.stream(s_):
        for j in range(n): fn(j)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            for j in range(n): fn(j)
    return gr
kinds = {"empty": lambda j: m.launch_empty(out), "cluster_nomem": lambda j: m.launch_gather(K, V, idxs[j], out, 0),
         "cluster_gather": lambda j: m.launch_gather(K, V, idxs[j], out, 1)}
gs = {(k, n): graph(f, n) for k, f in kinds.items() for n in (1, 9)}
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
res = {k: [] for k in gs}
a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
for rep in range(150):
    for k, gr in gs.items():
        flush.add_(1)
        torch.cuda.synchronize()
        a.record(); gr.replay(); b.record(); b.synchronize()
        res[k].append(a.elapsed_time(b) * 1e3)
med = {k: statistics.median(v) for k, v in res.items()}
for k in kinds:
    per = (med[(k, 9)] - med[(k, 1)]) / 8
    print(f"{k:16s} 1x {med[(k, 1)]:6.2f} us  9x {med[(k, 9)]:6.2f} us  -> per chained kernel {per:5.2f} us")
