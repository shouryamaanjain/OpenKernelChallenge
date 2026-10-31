# Do K[slot] / V[slot] gathers conflict in DRAM when both pools share the 2 MB alignment? Sorted per-CTA slot lists (lockstep
# sweep like the decode-full sorted mode), 128-byte K and V rows per token, cp.async into smem, 2 CTAs/SM. V base offset varied.
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__global__ void __launch_bounds__(128, 2) kv(const int* idx, const unsigned char* K, const unsigned char* V, int per, int vlag, unsigned* out) {
  extern __shared__ __align__(128) unsigned char sm[];   // 3 stages x 64 tokens x 256 B
  const int tid = threadIdx.x, fc = tid & 7, tk0 = tid >> 3;   // 16 tokens per pass, 4 passes per 64-token tile
  const int* ix = idx + (size_t)blockIdx.x * per;
  const int ntl = per / 64;
  for (int tl = 0; tl < ntl + 2; tl++) {
    if (tl < ntl) {
      unsigned char* st = sm + (tl % 3) * 64 * 256;
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const int t = tl * 64 + tk0 + 16 * k;
        const int tv = vlag ? max(0, t - vlag) : t;   // V of an earlier token of the sweep (lag) or the same token
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(st + (tk0 + 16 * k) * 256 + fc * 16)), "l"(K + (size_t)ix[t] * 128 + fc * 16) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(st + (tk0 + 16 * k) * 256 + 128 + fc * 16)), "l"(V + (size_t)ix[tv] * 128 + fc * 16) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  if (sm[tid] == 0x7f && tid == 999) out[0] = 1;
}
void run(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int64_t voff, int per, int nblk, int vlag, torch::Tensor out) {
  cudaFuncSetAttribute(kv, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * 64 * 256);
  kv<<<nblk, 128, 3 * 64 * 256, at::cuda::getCurrentCUDAStream()>>>(idx.data_ptr<int>(), K.data_ptr<unsigned char>(),
      V.data_ptr<unsigned char>() + voff, per, vlag, (unsigned*)out.data_ptr());
}
"""
m = load_inline("kvpair_t1", cpp_sources="void run(torch::Tensor idx, torch::Tensor K, torch::Tensor V, int64_t voff, int per, int nblk, int vlag, torch::Tensor out);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
NS = 1376128                      # decode16-full pool (16 x 86008 slots)
K = torch.randint(0, 255, (NS * 128 + (8 << 20),), dtype=torch.uint8, device="cuda")
V = torch.randint(0, 255, (NS * 128 + (8 << 20),), dtype=torch.uint8, device="cuda")
print("K base % 2MB:", K.data_ptr() % (2 << 20), " V base % 2MB:", V.data_ptr() % (2 << 20))
nblk, per = 256, 4992             # 256 CTAs x 78 tiles (~1.28M tokens)
perm = torch.randperm(NS, device="cuda", dtype=torch.int64)[: nblk * per].view(nblk, per)
idx = perm.sort(dim=1).values.to(torch.int32).contiguous()       # per-CTA sorted slots (lockstep sweep)
idxr = perm.to(torch.int32).contiguous()                          # unsorted
out = torch.zeros(4, dtype=torch.int32, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
def t(ix, voff, vlag):
    res = []
    for r in range(15):
        FL.sum(); torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); m.run(ix, K, V, voff, per, nblk, vlag, out); b.record(); torch.cuda.synchronize()
        res.append(a.elapsed_time(b) * 1e3)
    us = statistics.median(res)
    return us, nblk * per * 256 / us / 1e6
for name, ix in (("sorted", idx), ("unsorted", idxr)):
    for voff in (0, 4096, 1 << 20, (1 << 20) + 4096 * 3):
        for vlag in (0, 128):
            us, tb = t(ix, voff, vlag)
            print(f"{name:8s} V offset {voff:8d} lag {vlag:3d}: {us:7.1f} us  {tb:5.2f} TB/s")
