# Ordering hazards between LDG and cp.async (LDGSTS) in one warp, cold L2 (after a flush): clock64 deltas per mode.
import torch, statistics
from torch.utils.cpp_extension import load_inline
src = r"""
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ unsigned su(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }
__global__ void hz(const int* a, const int* bsrc, long long* out, int mode) {
  __shared__ __align__(16) int sm[1024];
  const int tid = threadIdx.x;
  const int* pa = a + blockIdx.x * 4096;       // cold line per CTA
  const int* pb = bsrc + blockIdx.x * 4096 + tid * 4;
  long long t0 = clock64(), t1 = 0, t2 = 0, t3 = 0;
  int v = 0;
  if (mode == 0) {         // LDG then cp.async: when is the cp.async issued, when does the LDG value arrive
    v = __ldg(pa);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(sm + tid * 4)), "l"(pb) : "memory");
    t1 = clock64();
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    if (v == 12345) sm[0] = 1;
    t2 = clock64();
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    t3 = clock64();
  } else if (mode == 1) {  // cp.async then LDG
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(sm + tid * 4)), "l"(pb) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    v = __ldg(pa);
    t1 = clock64();
    if (v == 12345) sm[0] = 1;
    t2 = clock64();
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    t3 = clock64();
  } else if (mode == 2) {  // LDG only
    v = __ldg(pa);
    t1 = clock64();
    if (v == 12345) sm[0] = 1;
    t2 = clock64();
    t3 = t2;
  } else if (mode == 3) {  // cp.async only
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(sm + tid * 4)), "l"(pb) : "memory");
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    t1 = clock64(); t2 = t1;
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    t3 = clock64();
  } else if (mode == 4) {  // two LDGs to different cold lines, second's value
    v = __ldg(pa);
    int w = __ldg(pb);
    t1 = clock64();
    if (v + w == 12345) sm[0] = 1;
    t2 = clock64(); t3 = t2;
  } else if (mode == 5) {  // LDG, then cp.async from ANOTHER warp (warp 1 issues the copy at start)
    if (tid < 32) { v = __ldg(pa); t1 = clock64(); if (v == 12345) sm[0] = 1; t2 = clock64(); t3 = t2; }
    else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(su(sm + tid * 4)), "l"(pb) : "memory");
      t1 = clock64();
      asm volatile("cp.async.commit_group;\n" ::: "memory");
      asm volatile("cp.async.wait_group 0;\n" ::: "memory");
      t3 = clock64(); t2 = t1;
    }
  }
  if (tid == 0 || tid == 32) {
    long long* o = out + (blockIdx.x * 2 + (tid >> 5)) * 4;
    o[0] = t1 - t0; o[1] = t2 - t0; o[2] = t3 - t0; o[3] = v;
  }
}
void run(torch::Tensor a, torch::Tensor b, torch::Tensor out, int mode) {
  hz<<<132, 64, 0, at::cuda::getCurrentCUDAStream()>>>(a.data_ptr<int>(), b.data_ptr<int>(), (long long*)out.data_ptr(), mode);
}
"""
m = load_inline("hz_t2", cpp_sources="void run(torch::Tensor a, torch::Tensor b, torch::Tensor out, int mode);", cuda_sources=src,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
A = torch.ones(132 * 4096, dtype=torch.int32, device="cuda"); Bt = torch.ones(132 * 4096, dtype=torch.int32, device="cuda")
out = torch.zeros(132 * 2 * 4, dtype=torch.int64, device="cuda")
FL = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
names = {0: "LDG -> cp.async", 1: "cp.async -> LDG", 2: "LDG only", 3: "cp.async only", 4: "LDG -> LDG", 5: "LDG warp0 / cp.async warp1"}
for mode in range(6):
    res = []
    for r in range(30):
        FL.sum(); torch.cuda.synchronize()
        m.run(A, Bt, out, mode); torch.cuda.synchronize()
        o = out.view(132, 2, 4).cpu()
        res.append(o)
    R = torch.stack(res).double()
    w0 = R[:, :, 0, :3].median(dim=1).values.median(dim=0).values
    w1 = R[:, :, 1, :3].median(dim=1).values.median(dim=0).values
    print(f"{names[mode]:28s} warp0: issue-done {w0[0]:6.0f}  value/after {w0[1]:6.0f}  copies landed {w0[2]:6.0f} clk | warp1: {w1[0]:6.0f} {w1[1]:6.0f} {w1[2]:6.0f}")
