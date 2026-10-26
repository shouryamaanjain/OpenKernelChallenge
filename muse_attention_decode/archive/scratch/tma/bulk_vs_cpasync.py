# Issue + landing time of random 128-byte row gathers into smem: 8 x cp.async.cg 16 B per row vs one cp.async.bulk
# 128 B per row (mbarrier complete_tx). One CTA of 128 threads per SM-slot, cold L2.
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <int MODE>
__global__ void __launch_bounds__(128) g(const uint8_t* base, const int* idx, int nrows, int64_t* clk, float* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ __align__(8) uint64_t bar;
  const int tid = threadIdx.x;
  const int* myidx = idx + blockIdx.x * nrows;
  if (tid == 0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(smem_u32(&bar))); asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
  __syncthreads();
  long long t0 = clock64();
  if (MODE == 0) {   // 8 lanes x 16 B per row
    for (int k = tid; k < nrows * 8; k += 128) {
      const int r = k >> 3, c = k & 7;
      const uint8_t* srcp = base + (size_t)myidx[r] * 128 + c * 16;
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(sm + r * 144 + c * 16)), "l"(srcp) : "memory");
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    long long t1 = clock64();
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();
    long long t2 = clock64();
    if (tid == 0) { clk[blockIdx.x * 2] = t1 - t0; clk[blockIdx.x * 2 + 1] = t2 - t0; }
  } else {           // one bulk copy per row
    if (tid == 0) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(smem_u32(&bar)), "r"(nrows * 128) : "memory");
    __syncthreads();
    for (int r = tid; r < nrows; r += 128) {
      const uint8_t* srcp = base + (size_t)myidx[r] * 128;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 128, [%2];\n"
                   :: "r"(smem_u32(sm + r * 144)), "l"(srcp), "r"(smem_u32(&bar)) : "memory");
    }
    long long t1 = clock64();
    uint32_t done = 0;
    while (!done) asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], 0;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(done) : "r"(smem_u32(&bar)) : "memory");
    __syncthreads();
    long long t2 = clock64();
    if (tid == 0) { clk[blockIdx.x * 2] = t1 - t0; clk[blockIdx.x * 2 + 1] = t2 - t0; }
  }
  if (tid == 0) sink[blockIdx.x] = (float)sm[(nrows - 1) * 144 + 5];
}
void run(torch::Tensor base, torch::Tensor idx, torch::Tensor clk, torch::Tensor sink, int64_t mode, int64_t ctas, int64_t nrows) {
  const int smem = nrows * 144;
  auto st = at::cuda::getCurrentCUDAStream();
  if (mode == 0) { cudaFuncSetAttribute(g<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); g<0><<<ctas, 128, smem, st>>>(base.data_ptr<uint8_t>(), idx.data_ptr<int>(), nrows, clk.data_ptr<int64_t>(), sink.data_ptr<float>()); }
  else { cudaFuncSetAttribute(g<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); g<1><<<ctas, 128, smem, st>>>(base.data_ptr<uint8_t>(), idx.data_ptr<int>(), nrows, clk.data_ptr<int64_t>(), sink.data_ptr<float>()); }
}
'''
m = load_inline("bulkvscp_v1", cpp_sources="void run(torch::Tensor base, torch::Tensor idx, torch::Tensor clk, torch::Tensor sink, int64_t mode, int64_t ctas, int64_t nrows);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
NSLOT = 4 << 20
base = torch.randint(0, 255, (NSLOT * 128,), dtype=torch.uint8, device="cuda")
flush = torch.ones(64 << 20, device="cuda")
for ctas in (16, 132, 264):
    for nrows in (128, 256, 512):
        idx = torch.randint(0, NSLOT, (ctas * nrows,), dtype=torch.int32, device="cuda")
        clk = torch.zeros(ctas * 2, dtype=torch.int64, device="cuda"); sink = torch.zeros(ctas, device="cuda")
        res = []
        for mode in (0, 1):
            vals = []
            for r in range(10):
                flush.sum(); torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); m.run(base, idx, clk, sink, mode, ctas, nrows); e1.record(); torch.cuda.synchronize()
                c = clk.view(-1, 2).double()
                vals.append((c[:, 0].mean().item(), c[:, 1].mean().item(), e0.elapsed_time(e1) * 1e3))
            res.append([statistics.median(v[j] for v in vals) for j in range(3)])
        print(f"ctas {ctas:3d} rows/CTA {nrows:4d}:  cp.async 16B: issue {res[0][0]:6.0f} clk, landed {res[0][1]:6.0f} clk, kernel {res[0][2]:6.1f} us   |  bulk 128B: issue {res[1][0]:6.0f}, landed {res[1][1]:6.0f}, kernel {res[1][2]:6.1f} us", flush=True)
