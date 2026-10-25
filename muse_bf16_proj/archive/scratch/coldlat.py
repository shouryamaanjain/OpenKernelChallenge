# cold-start latency: time from kernel entry until the first 16 B (LDG / cp.async) or a 16 KB TMA tile arrives,
# with L2 flushed before each launch; 128 CTAs, each reading its own region (plus a shared region for TMA x)
import os, sys, statistics, torch
from torch.utils.cpp_extension import load_inline
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory"); return t; }
__global__ void k_ldg(const uint4* src, long long* out) {
  long long t0 = gt();
  uint4 v; asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src + (size_t)blockIdx.x * 4096 + threadIdx.x));
  if (v.x == 0x12345678u) out[4095] = 1;
  long long t1 = gt();
  if (threadIdx.x == 0) { out[blockIdx.x * 2] = t0; out[blockIdx.x * 2 + 1] = t1; }
}
__global__ void k_cpasync(const uint4* src, long long* out) {
  __shared__ __align__(16) uint4 buf[128];
  long long t0 = gt();
  uint32_t d = (uint32_t)__cvta_generic_to_shared(&buf[threadIdx.x]);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(src + (size_t)blockIdx.x * 4096 + threadIdx.x) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  long long t1 = gt();
  if (buf[threadIdx.x].x == 0x12345678u) out[4095] = 1;
  if (threadIdx.x == 0) { out[blockIdx.x * 2] = t0; out[blockIdx.x * 2 + 1] = t1; }
}
__global__ void k_tma(const __grid_constant__ CUtensorMap map, long long* out, int pf) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) uint64_t bar;
  long long t0 = gt();
  if (threadIdx.x == 0) {
    if (pf) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&map) : "memory");
    uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(b));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(16384) : "memory");
    uint32_t d = (uint32_t)__cvta_generic_to_shared(sm);
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(d), "l"((uint64_t)&map), "r"(0), "r"((int)blockIdx.x * 128), "r"(b) : "memory");
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0; @!P bra W_%=; }" :: "r"(b) : "memory");
    long long t1 = gt();
    out[blockIdx.x * 2] = t0; out[blockIdx.x * 2 + 1] = t1;
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 enc() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) { cudaDriverEntryPointQueryResult q; cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q); }
  return fn;
}
void run(int64_t kind, torch::Tensor src, torch::Tensor out) {
  auto st = at::cuda::getCurrentCUDAStream();
  if (kind == 0) k_ldg<<<128, 128, 0, st>>>((const uint4*)src.data_ptr(), (long long*)out.data_ptr());
  else if (kind == 1) k_cpasync<<<128, 128, 0, st>>>((const uint4*)src.data_ptr(), (long long*)out.data_ptr());
  else {
    CUtensorMap map; cuuint64_t dims[2] = {64, (cuuint64_t)(128 * 128)}; cuuint64_t strides[1] = {128}; cuuint32_t box[2] = {64, 128}; cuuint32_t es[2] = {1, 1};
    enc()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, src.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    cudaFuncSetAttribute(k_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, 17408);
    k_tma<<<128, 128, 17408, st>>>(map, (long long*)out.data_ptr(), kind == 3);
  }
}
"""
ext = load_inline("coldlat", cpp_sources="void run(int64_t kind, torch::Tensor src, torch::Tensor out);", cuda_sources=SRC, functions=["run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
src = torch.randn(128 * 4096 * 4, device='cuda')
out = torch.zeros(4096, dtype=torch.int64, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
for kind, nm in ((0, "ldg"), (1, "cp.async"), (2, "tma"), (3, "tma+prefetch")):
    lat, starts = [], []
    for rep in range(9):
        FL.sum(); torch.cuda.synchronize()
        ext.run(kind, src, out); torch.cuda.synchronize()
        d = out[:256].view(128, 2).cpu().double()
        lat.append(float((d[:, 1] - d[:, 0]).median()) / 1e3)
        starts.append(float((d[:, 0].max() - d[:, 0].min())) / 1e3)
    print(f"{nm:14s} first-data latency median {statistics.median(lat):.2f} us (CTA start spread {statistics.median(starts):.2f} us)", flush=True)
