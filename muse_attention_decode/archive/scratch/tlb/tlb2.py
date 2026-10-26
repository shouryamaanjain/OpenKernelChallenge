# Dependent single-load latencies after an L2 flush: same page vs new 2 MB pages vs a buffer untouched for a while.
import torch
from torch.utils.cpp_extension import load_inline
src = r"""
#include <torch/extension.h>
__device__ __forceinline__ unsigned long long gtd(int dep) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "r"(dep) : "memory"); return t; }
__device__ __forceinline__ int ldv(const int* p) { int v; asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__global__ void lat(const int* a, const long long* offs, int n, long long* out) {
  __shared__ long long so[64];
  if (threadIdx.x < n) so[threadIdx.x] = offs[threadIdx.x];
  __syncthreads();
  if (threadIdx.x != 0) return;
  int acc = 0;
  for (int i = 0; i < n; i++) {
    unsigned long long t0 = 0;
    if (acc != 0x7654321) t0 = gtd(acc); else t0 = 1;
    int v = ldv(a + so[i] + (acc & 0));
    unsigned long long t1 = 0;
    if (v != 0x7654321) t1 = gtd(v); else t1 = 1;
    acc += v;
    out[i] = t1 - t0;
  }
  out[n] = acc;
}
void run(torch::Tensor a, torch::Tensor offs, torch::Tensor out) {
  lat<<<1, 64>>>(a.data_ptr<int>(), reinterpret_cast<const long long*>(offs.data_ptr<int64_t>()), (int)offs.numel(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()));
}
"""
m = load_inline("tlb_lat4", cpp_sources="void run(torch::Tensor a, torch::Tensor offs, torch::Tensor out);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
A = torch.ones(1024 << 20 >> 2, dtype=torch.int32, device="cuda")   # 1 GB
B = torch.ones(384 << 20 >> 2, dtype=torch.float32, device="cuda")
MB = 1 << 18
names = ["A+0", "A+4KB", "A+8KB", "A+64KB+4K", "A+1MB", "A+2MB", "A+2MB+4KB", "A+4MB", "A+6MB", "A+8MB", "A+8MB+4KB",
         "A+500MB", "A+500MB+4KB", "A+700MB", "A+900MB", "A+900MB+4KB", "A+0 again", "A+4KB again"]
offv = [0, 1024, 2048, 16384 + 1024, MB, 2 * MB, 2 * MB + 1024, 4 * MB, 6 * MB, 8 * MB, 8 * MB + 1024,
        500 * MB, 500 * MB + 1024, 700 * MB, 900 * MB, 900 * MB + 1024, 0, 1024]
offs = torch.tensor(offv, dtype=torch.int64, device="cuda")
out = torch.zeros(len(names) + 1, dtype=torch.int64, device="cuda")
for mode in ("flush-only", "touch-A-then-flush"):
    res = []
    for rep in range(8):
        if mode == "touch-A-then-flush":
            A.sum()
        B.sum(); torch.cuda.synchronize()
        m.run(A, offs, out); torch.cuda.synchronize()
        res.append(out[:-1].cpu())
    r = torch.stack(res[2:]).double().median(0).values
    print(mode)
    for n, v in zip(names, r.tolist()):
        print(f"   {n:14s} {v:6.0f} ns")
