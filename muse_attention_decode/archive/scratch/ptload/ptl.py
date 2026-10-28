# Page-table chunk load into shared memory: n ints per CTA, 2 CTAs/SM worth of CTAs. Modes: 0 cp.async 4 B,
# 1 cp.async 16 B, 2 LDG.32 + STS, 3 TMA bulk. Cold L2 (flush). Time per launch (graph replay minus empty graph).
import torch, statistics, sys
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
template <int MODE>
__global__ void __launch_bounds__(128, 2) k(const int* pt, int n, int* out) {
  extern __shared__ __align__(16) int sm[];
  __shared__ __align__(8) unsigned long long bar;
  const int* src = pt + (size_t)blockIdx.x * n;
  const int tid = threadIdx.x;
  if (MODE == 0) {
    for (int i = tid; i < n; i += 128) asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(su(sm + i)), "l"(src + i) : "memory");
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
  } else if (MODE == 1) {
    for (int i = tid; i < n / 4; i += 128) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(sm + 4 * i)), "l"(src + 4 * i) : "memory");
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
  } else if (MODE == 2) {
    for (int i = tid; i < n; i += 128) sm[i] = __ldg(src + i);
  } else {
    const unsigned b = su(&bar);
    if (tid == 0) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\nfence.mbarrier_init.release.cluster;\n" :: "r"(b) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(n * 4) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" :: "r"(su(sm)), "l"(src), "r"(n * 4), "r"(b) : "memory");
    }
    __syncthreads();
    unsigned done = 0;
    while (!done) asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], 0;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(done) : "r"(b) : "memory");
  }
  __syncthreads();
  if (sm[tid * 7 % n] == 123456789) out[0] = 1;
}
void run(torch::Tensor pt, int64_t n, int64_t ctas, int64_t mode, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  size_t smem = n * 4;
  #define L(M) { cudaFuncSetAttribute(k<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); k<M><<<ctas, 128, smem, st>>>(pt.data_ptr<int>(), (int)n, out.data_ptr<int>()); }
  if (mode == 0) L(0) else if (mode == 1) L(1) else if (mode == 2) L(2) else L(3)
}
"""
m = load_inline("ptl_t1", cpp_sources="void run(torch::Tensor pt, int64_t n, int64_t ctas, int64_t mode, torch::Tensor out);",
                cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
dev = "cuda"
pt = torch.randint(0, 1 << 20, (264 * 12288,), dtype=torch.int32, device=dev)
out = torch.zeros(4, dtype=torch.int32, device=dev)
flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
x = torch.zeros(1, device=dev)
gb = graph(lambda: x.add_(1))
for n in (128, 1024, 5376, 10752):
    gs = [graph(lambda md=md: m.run(pt, n, 256, md, out)) for md in range(4)]
    ts = [[] for _ in gs]; tb = []
    for r in range(40):
        for k_, g in enumerate(gs + [gb]):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); torch.cuda.synchronize()
            (ts[k_] if k_ < len(gs) else tb).append(a.elapsed_time(b) * 1e3)
    base = statistics.median(tb)
    print(f"n={n:6d}: " + "  ".join(f"{nm} {statistics.median(t) - base:6.2f}" for nm, t in zip(("cp4", "cp16", "ldg", "tma"), ts)), flush=True)
print("DONE")
