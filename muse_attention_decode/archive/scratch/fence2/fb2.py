# Does fence.mbarrier_init.release.cluster wait for OTHER threads' outstanding loads? (local H100 / H200 probe)
import torch, statistics
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ long long clk() { long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t) :: "memory"); return t; }
__global__ void fb(const float* src, float* sink, long long* out, int mode) {
  __shared__ __align__(16) unsigned long long bars[96];
  __shared__ __align__(16) float buf[128 * 4];
  const unsigned b0 = (unsigned)__cvta_generic_to_shared(bars);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float v = 0.f;
  __syncthreads();
  const long long tstart = clk();
  // other warps (1..3) put cold loads in flight: mode 1 = ld.global (used at the end), 2 = cp.async 16B
  if (warp >= 1 && (mode & 3)) {
    const float* p = src + ((size_t)blockIdx.x * 128 + tid) * 1024;   // a distinct cold line per thread
    if (mode & 1) v = __ldcg(p);
    if (mode & 2) {
      const unsigned d = (unsigned)__cvta_generic_to_shared(buf + tid * 4);
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(d), "l"(p) : "memory");
      asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
  }
  // same warp, other lane (mode 4)
  if (warp == 0 && lane == 1 && (mode & 4)) v = __ldcg(src + (size_t)blockIdx.x * 131072 + 77 * 1024);
  if (tid == 0) {
    while (clk() - tstart < 300) { }    // the others' loads are issued and in flight
    const long long t0 = clk();
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(b0) : "memory");
    if (mode & 8) asm volatile("fence.acq_rel.cta;\n" ::: "memory");
    else asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    const long long t1 = clk();
    out[blockIdx.x * 4 + 0] = t1 - t0;
  }
  if (warp >= 1 && (mode & 2)) asm volatile("cp.async.wait_group 0;\n" ::: "memory");
  if (tid == 33) out[blockIdx.x * 4 + 1] = clk() - tstart;   // when warp 1's load landed (approx)
  if (v == 123.f || buf[tid] == 123.f) sink[0] = v;
}
void run(torch::Tensor src, torch::Tensor sink, torch::Tensor out, int64_t mode) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(2, 1, 1); cfg.blockDim = dim3(128, 1, 1); cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, fb, (const float*)src.data_ptr<float>(), sink.data_ptr<float>(), reinterpret_cast<long long*>(out.data_ptr<int64_t>()), (int)mode);
}
"""
m = load_inline("fb2_probe", cpp_sources="void run(torch::Tensor src, torch::Tensor sink, torch::Tensor out, int64_t mode);",
                cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
src = torch.ones(1 << 26, device="cuda"); sink = torch.zeros(4, device="cuda"); out = torch.zeros(8, dtype=torch.int64, device="cuda")
flush = torch.ones(96 << 20, dtype=torch.float32, device="cuda")
for mode, name in ((0, "no other loads"), (1, "warps 1-3 ld.global cold"), (2, "warps 1-3 cp.async cold"),
                   (4, "warp 0 lane 1 ld.global cold"), (9, "warps 1-3 ld + fence.acq_rel.cta instead")):
    vals = []
    for r in range(15):
        flush.sum(); torch.cuda.synchronize()
        m.run(src, sink, out, mode); torch.cuda.synchronize()
        vals.append(out.tolist()[:2])
    print(f"FB2 {name:40s} fence clk {int(statistics.median(v[0] for v in vals)):6d}   warp1 load done clk {int(statistics.median(v[1] for v in vals)):6d}", flush=True)
