# First-load latency per CTA: cold (after a 256 MB flush read) vs warm, for loads spread over a 50 MB buffer vs one page.
import os, sys, torch, statistics
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__global__ void kern(const uint4* __restrict__ w, long long stride16, long long* tl, int nload) {
  if (threadIdx.x != 0) return;
  long long t0 = gt();
  const uint4* p = w + (size_t)blockIdx.x * stride16;
  uint4 v = make_uint4(0,0,0,0);
  long long t1 = 0, t2 = 0;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
  t1 = gt() + (v.x & 0);   // dependent on the load
  if (v.x == 0x12345678u) tl[0] = 1;
  t1 = gt();
  // second load: 64 KB further (same 2 MB page most likely), cold line
  const uint4* q = p + 4096;
  uint4 u;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "l"(q) : "memory");
  if (u.x == 0x12345678u) tl[1] = 1;
  t2 = gt();
  tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t1; tl[blockIdx.x * 4 + 2] = t2;
}
void run(torch::Tensor w, torch::Tensor tl, int64_t G, int64_t stride16) {
  kern<<<G, 32, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), stride16, (long long*)tl.data_ptr(), 1);
}
'''
ext = load_inline("tlbtest", cpp_sources="void run(torch::Tensor w, torch::Tensor tl, int64_t G, int64_t stride16);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
FLsmall = torch.ones(4 << 20, dtype=torch.float32, device='cuda')    # 16 MB: evicts little
w = torch.randint(0, 255, (64 << 20,), dtype=torch.uint8, device='cuda')
G = 132
tl = torch.zeros(G * 4, dtype=torch.int64, device='cuda')
def meas(stride_bytes, mode, reps=15):
    a, b = [], []
    for r in range(reps):
        if mode == "cold": FL.sum()
        elif mode == "warm":
            ext.run(w, tl, G, stride_bytes // 16)      # same addresses just touched
        elif mode == "l2cold_tlbwarm":
            FL.sum(); torch.cuda.synchronize()
            # touch one line in every 2 MB page of w (warms TLB / page walk caches), different lines than the test reads
            w.view(-1)[1024::(2 << 20)].sum()
        torch.cuda.synchronize()
        ext.run(w, tl, G, stride_bytes // 16); torch.cuda.synchronize()
        d = tl.view(G, 4).cpu().double()
        a.append(statistics.median(((d[:, 1] - d[:, 0]) / 1e3).tolist())); b.append(statistics.median(((d[:, 2] - d[:, 1]) / 1e3).tolist()))
    return statistics.median(a), statistics.median(b)
for stride, nm in ((384 * 1024, "spread 50MB"), (4096, "one page")):
    for mode in ("cold", "l2cold_tlbwarm", "warm"):
        a, b = meas(stride, mode)
        print(f"{nm:12s} {mode:15s}: first load {a:.3f} us, second (64KB away) {b:.3f} us")
