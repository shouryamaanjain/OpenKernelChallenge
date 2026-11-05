# Gather-bandwidth ceiling for the attention problem's page-size-1 KV layout (H100 local):
# every token = one random 128 B K row + one random 128 B V row (separate tensors), pool = B x max_pages slots.
# Modes: rand (page-table order), sorted-in-chunks of S rows (what the HS kernel does per CTA), fully sorted, sequential.
import os, sys, fcntl, time
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
__global__ void gather_kernel(const uint4* __restrict__ K, const uint4* __restrict__ V, const int* __restrict__ idx,
                              long long nrows, unsigned* __restrict__ out) {
  // 8 threads per 128 B row (16 B each); a warp covers 4 rows per step; U independent steps in flight per thread
  constexpr int U = 8;
  const int lane8 = threadIdx.x & 7;
  const long long rows_per_step = (long long)gridDim.x * blockDim.x / 8;
  long long r = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 8;
  unsigned acc = 0;
  for (; r < nrows; r += rows_per_step * U) {
    uint4 kv[U], vv[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const long long rr = r + (long long)u * rows_per_step;
      if (rr < nrows) {
        const long long s = idx[rr];
        kv[u] = __ldcs(K + s * 8 + lane8);
        vv[u] = __ldcs(V + s * 8 + lane8);
      } else { kv[u] = make_uint4(0,0,0,0); vv[u] = kv[u]; }
    }
#pragma unroll
    for (int u = 0; u < U; u++) acc ^= kv[u].x ^ kv[u].y ^ kv[u].z ^ kv[u].w ^ vv[u].x ^ vv[u].y ^ vv[u].z ^ vv[u].w;
  }
  if (acc == 0x12345678u) out[0] = acc;  // keep the loads alive
}
double run_gather(torch::Tensor K, torch::Tensor V, torch::Tensor idx, torch::Tensor out, int blocks, int threads, int reps) {
  const long long n = idx.numel();
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  for (int i = 0; i < 2; i++) gather_kernel<<<blocks, threads>>>((const uint4*)K.data_ptr(), (const uint4*)V.data_ptr(), idx.data_ptr<int>(), n, (unsigned*)out.data_ptr());
  cudaEventRecord(a);
  for (int i = 0; i < reps; i++) gather_kernel<<<blocks, threads>>>((const uint4*)K.data_ptr(), (const uint4*)V.data_ptr(), idx.data_ptr<int>(), n, (unsigned*)out.data_ptr());
  cudaEventRecord(b); cudaEventSynchronize(b);
  float ms = 0.f; cudaEventElapsedTime(&ms, a, b);
  cudaEventDestroy(a); cudaEventDestroy(b);
  return (double)ms * 1e3 / reps;  // us per gather
}
"""
CPP = "double run_gather(torch::Tensor K, torch::Tensor V, torch::Tensor idx, torch::Tensor out, int blocks, int threads, int reps);"
m = load_inline("atst_gatherbw_v1", cpp_sources=CPP, cuda_sources=SRC, functions=["run_gather"], extra_cuda_cflags=["-O3", "-arch=sm_90a"])

B, CTX = 32, 80000
max_pages = int(CTX * 1.075) + 1 + 1
total = B * max_pages
dev = "cuda"
g = torch.Generator(device=dev).manual_seed(12345)
K = torch.randint(0, 255, (total, 128), dtype=torch.uint8, device=dev, generator=g)
V = torch.randint(0, 255, (total, 128), dtype=torch.uint8, device=dev, generator=g)
perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
seq = CTX  # every sequence reads CTX rows (mean length)
rows_rand = torch.cat([perm[b * max_pages: b * max_pages + seq] for b in range(B)])
n = rows_rand.numel()
def chunk_sort(x, S):
    pad = (-x.numel()) % S
    y = torch.cat([x, x.new_full((pad,), -1)]).view(-1, S)
    y, _ = torch.sort(y, dim=1)
    y = y.flatten()
    return y[y >= 0][: x.numel()] if pad else y
modes = {"rand": rows_rand, "sort_S2048": chunk_sort(rows_rand, 2048), "sort_S10000": chunk_sort(rows_rand, 10000),
         "sort_all": torch.sort(rows_rand)[0], "seq": torch.arange(n, dtype=torch.int32, device=dev)}
out = torch.zeros(4, dtype=torch.int32, device=dev)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
byt = n * 256
print(f"rows {n} (B {B} x {seq}), bytes {byt / 1e6:.0f} MB, pool {total * 256 / 1e6:.0f} MB")
for name, idx in modes.items():
    for blocks, threads in ((132 * 8, 256), (132 * 16, 256)):
        us = min(m.run_gather(K, V, idx.contiguous(), out, blocks, threads, 10) for _ in range(3))
        print(f"{name:12s} grid {blocks:5d}x{threads}: {us:8.1f} us  {byt / us / 1e6:6.2f} TB/s")
