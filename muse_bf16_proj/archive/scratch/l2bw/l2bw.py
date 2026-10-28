# L2 egress bandwidth: every CTA (1 per SM) reads an L2-resident buffer (LDG.128 or TMA bulk copies into smem),
# all CTAs together, many bytes in flight. usage (container): python scratch/l2bw/l2bw.py
import torch, time
from torch.utils.cpp_extension import load_inline
SRC = r'''
#include <cuda_runtime.h>
#include <stdint.h>
__global__ void __launch_bounds__(512, 1) ldg_k(const int4* __restrict__ buf, size_t nvec, int iters, int stride_cta, int4* sink) {
  int4 acc = make_int4(0, 0, 0, 0);
  const size_t tid = threadIdx.x, nt = blockDim.x;
  const size_t mask = nvec - 1;
  size_t base = ((size_t)blockIdx.x * stride_cta) & mask;
  for (int it = 0; it < iters; it++) {
    #pragma unroll 8
    for (int u = 0; u < 8; u++) {
      size_t idx = (base + (size_t)u * nt + tid) & mask;
      int4 v = __ldcg(buf + idx);
      acc.x ^= v.x; acc.y ^= v.y; acc.z ^= v.z; acc.w ^= v.w;
    }
    base = (base + 8 * nt) & mask;
  }
  if (acc.x == 0x12345678) sink[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// TMA bulk: one elected thread issues NB copies of CB bytes into a ring of NB slots, waits, repeats
__global__ void __launch_bounds__(128, 1) tma_k(const uint8_t* __restrict__ buf, size_t nbytes, int iters, int CB, int NB, int stride_cta, int* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ uint64_t bar[16];
  if (threadIdx.x == 0) {
    for (int i = 0; i < NB; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(smem_u32(&bar[i])));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    size_t off = ((size_t)blockIdx.x * stride_cta) & (nbytes - 1);
    uint32_t ph = 0;
    for (int it = 0; it < iters; it++) {
      for (int i = 0; i < NB; i++) {
        if (it > 0) {
          uint32_t done = 0;
          while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_u32(&bar[i])), "r"(ph ^ 1));
        }
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(&bar[i])), "r"(CB));
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(smem_u32(sm + (size_t)i * CB)), "l"(buf + off), "r"(CB), "r"(smem_u32(&bar[i])) : "memory");
        off += CB; if (off + CB > nbytes) off = 0;
      }
      ph ^= 1;
    }
    for (int i = 0; i < NB; i++) {
      uint32_t done = 0;
      while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_u32(&bar[i])), "r"(ph ^ 1));
    }
    if (sm[5] == 123 && sm[77] == 45) sink[blockIdx.x] = 1;
  }
}
// cp.async 16 B per thread into a smem ring of NB stages (each stage = blockDim.x * 16 * U bytes), commit groups
__global__ void __launch_bounds__(512, 1) cpa_k(const uint8_t* __restrict__ buf, size_t nbytes, int iters, int U, int NB, int stride_cta, int* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  const size_t mask = nbytes - 1;
  size_t off = ((size_t)blockIdx.x * stride_cta) & mask;
  const int stage = blockDim.x * 16 * U;
  for (int it = 0; it < iters; it++) {
    for (int b = 0; b < NB; b++) {
      for (int u = 0; u < U; u++) {
        size_t g = (off + (size_t)(u * blockDim.x + threadIdx.x) * 16) & mask;
        uint32_t d = smem_u32(sm + b * stage + (u * blockDim.x + threadIdx.x) * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(buf + g) : "memory");
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
      off = (off + stage) & mask;
      asm volatile("cp.async.wait_group 2;" ::: "memory");
    }
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if (sm[threadIdx.x] == 123 && sm[threadIdx.x + 77] == 45 && threadIdx.x == 999) sink[blockIdx.x] = 1;
}
// TMA bulk issued by P warps' lane 0 (each its own ring of NB slots of CB bytes)
__global__ void __launch_bounds__(128, 1) tmap_k(const uint8_t* __restrict__ buf, size_t nbytes, int iters, int CB, int NB, int P, int stride_cta, int* sink) {
  extern __shared__ __align__(1024) uint8_t sm[];
  __shared__ uint64_t bar[4][16];
  const int w = threadIdx.x / 32;
  if ((threadIdx.x & 31) == 0 && w < P) {
    for (int i = 0; i < NB; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(smem_u32(&bar[w][i])));
    asm volatile("fence.mbarrier_init.release.cluster;");
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0 && w < P) {
    size_t off = ((size_t)blockIdx.x * stride_cta + (size_t)w * (nbytes / 4)) & (nbytes - 1);
    uint32_t ph = 0;
    uint8_t* my = sm + (size_t)w * NB * CB;
    for (int it = 0; it < iters; it++) {
      for (int i = 0; i < NB; i++) {
        if (it > 0) {
          uint32_t done = 0;
          while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_u32(&bar[w][i])), "r"(ph ^ 1));
        }
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(smem_u32(&bar[w][i])), "r"(CB));
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(smem_u32(my + (size_t)i * CB)), "l"(buf + off), "r"(CB), "r"(smem_u32(&bar[w][i])) : "memory");
        off += CB; if (off + CB > nbytes) off = 0;
      }
      ph ^= 1;
    }
    for (int i = 0; i < NB; i++) {
      uint32_t done = 0;
      while (!done) asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }" : "=r"(done) : "r"(smem_u32(&bar[w][i])), "r"(ph ^ 1));
    }
    if (my[5] == 123 && my[77] == 45) sink[blockIdx.x] = 1;
  }
}
void cpa(torch::Tensor buf, int64_t iters, int64_t U, int64_t NB, int64_t nthr, int64_t stride, torch::Tensor sink, int64_t grid) {
  cudaFuncSetAttribute(cpa_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
  cpa_k<<<grid, nthr, nthr * 16 * U * NB>>>((const uint8_t*)buf.data_ptr(), buf.numel(), iters, U, NB, stride, (int*)sink.data_ptr());
}
void tmap(torch::Tensor buf, int64_t iters, int64_t CB, int64_t NB, int64_t P, int64_t stride, torch::Tensor sink, int64_t grid) {
  cudaFuncSetAttribute(tmap_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
  tmap_k<<<grid, 128, CB * NB * P>>>((const uint8_t*)buf.data_ptr(), buf.numel(), iters, CB, NB, P, stride, (int*)sink.data_ptr());
}
void ldg(torch::Tensor buf, int64_t iters, int64_t nthr, int64_t stride, torch::Tensor sink, int64_t grid) {
  ldg_k<<<grid, nthr>>>((const int4*)buf.data_ptr(), buf.numel() / 16, iters, stride, (int4*)sink.data_ptr());
}
void tma(torch::Tensor buf, int64_t iters, int64_t CB, int64_t NB, int64_t stride, torch::Tensor sink, int64_t grid) {
  cudaFuncSetAttribute(tma_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024);
  tma_k<<<grid, 128, CB * NB>>>((const uint8_t*)buf.data_ptr(), buf.numel(), iters, CB, NB, stride, (int*)sink.data_ptr());
}
'''
CPP = ("void cpa(torch::Tensor buf, int64_t iters, int64_t U, int64_t NB, int64_t nthr, int64_t stride, torch::Tensor sink, int64_t grid);\n"
       "void tmap(torch::Tensor buf, int64_t iters, int64_t CB, int64_t NB, int64_t P, int64_t stride, torch::Tensor sink, int64_t grid);\n"
       "void ldg(torch::Tensor buf, int64_t iters, int64_t nthr, int64_t stride, torch::Tensor sink, int64_t grid);\n"
       "void tma(torch::Tensor buf, int64_t iters, int64_t CB, int64_t NB, int64_t stride, torch::Tensor sink, int64_t grid);\n")
ext = load_inline("l2bw_v3", cpp_sources=CPP, cuda_sources=SRC, functions=["ldg", "tma", "cpa", "tmap"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
nsm = torch.cuda.get_device_properties(0).multi_processor_count
sink = torch.zeros(1 << 20, dtype=torch.int32, device=dev)
def tm(f, reps=5):
    f(); torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); f(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e-3)
    return sorted(ts)[len(ts) // 2]
for MB in (1, 2, 4, 16):
    buf = torch.randint(0, 255, (MB << 20,), dtype=torch.uint8, device=dev)
    for nthr in (256, 512):
        iters = 200
        tot = iters * 8 * nthr * 16 * nsm
        t = tm(lambda: ext.ldg(buf, iters, nthr, 1 << 16, sink, nsm))
        print(f"LDG   {MB:2d} MB thr {nthr}: {tot / t / 1e12:6.2f} TB/s, {tot / nsm / t / 1e9:6.1f} GB/s per SM", flush=True)
    for nthr, U, NB in ((256, 2, 4), (512, 1, 4), (512, 2, 3)):
        iters = 60
        tot = iters * NB * nthr * 16 * U * nsm
        t = tm(lambda: ext.cpa(buf, iters, U, NB, nthr, 1 << 16, sink, nsm))
        print(f"CPA   {MB:2d} MB thr {nthr} U {U} NB {NB}: {tot / t / 1e12:6.2f} TB/s, {tot / nsm / t / 1e9:6.1f} GB/s per SM", flush=True)
    for CB, NB, P in ((32768, 3, 1), (16384, 3, 2), (8192, 4, 4), (16384, 3, 4)):
        iters = max(1, (64 << 20) // (CB * NB * P * 8))
        tot = iters * CB * NB * P * nsm
        t = tm(lambda: ext.tmap(buf, iters, CB, NB, P, 1 << 16, sink, nsm))
        print(f"TMA   {MB:2d} MB CB {CB // 1024:2d} KB x {NB} x P{P}: {tot / t / 1e12:6.2f} TB/s, {tot / nsm / t / 1e9:6.1f} GB/s per SM", flush=True)
