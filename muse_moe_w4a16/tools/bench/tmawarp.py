"""Per-warp hold behind the warp's OWN TMA bulk copies? 132 CTAs x 256 threads, dynamic smem; warp 0 keeps NS x 16 KB
TMA bulk copies (DRAM source) in flight. Probes (dependent chains of L2-hit ld.global.cg and of atomicAdd on L2-resident
counters), each timed per load:
  A: warp 1 (never issues async copies)
  B: warp 0 itself, right after it filled its window with TMA copies (its own copies pending)
usage: python bench/tmawarp.py   (takes /work/.gpu.lock)"""
import os, fcntl, statistics
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ unsigned long long c64() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t ldcg(const uint32_t* p) { uint32_t v; asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__global__ void __launch_bounds__(256, 1) k(const uint8_t* wsrc, uint32_t* probe, unsigned long long* out, int niter, int ns) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) unsigned long long bar[16];
  __shared__ int started;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned CH = 16384;
  if (tid == 0) { started = 0; for (int i = 0; i < 16; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&bar[i]))); }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  uint32_t* pr = probe + (size_t)blockIdx.x * 4096;  // this CTA's probe lines (L2-resident: written by the host before)
  if (warp == 0) {
    const uint8_t* src = wsrc + (size_t)blockIdx.x * niter * CH;
    unsigned long long tb = 0, tc = 0; int nb = 0;
    for (int i = 0; i < niter; i++) {
      const int s = i % ns;
      const unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
      if (i >= ns && lane == 0) {
        const unsigned par = ((i / ns) - 1) & 1;
        asm volatile("{ .reg .pred P; W: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W; }" :: "r"(b), "r"(par) : "memory");
      }
      __syncwarp();
      if (lane == 0) {
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(CH) : "memory");
        const unsigned dst = (unsigned)__cvta_generic_to_shared(sm + (size_t)s * CH);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "l"(src + (size_t)i * CH), "r"(CH), "r"(b) : "memory");
      }
      __syncwarp();
      if (i == ns && lane == 0) atomicExch(&started, 1);
      // B: every 16 copies (window full), this warp times a 4-load ld.cg chain and a 4-atomic chain on L2-resident lines
      if (i >= ns && (i % 16) == 0 && nb < 8 && lane < 8) {
        uint32_t off = 0;
        unsigned long long t0 = c64();
        for (int j = 0; j < 4; j++) off += ldcg(pr + 1024 + ((nb * 4 + j) * 32 + lane) + off);
        unsigned long long t1 = c64();
        for (int j = 0; j < 4; j++) off += atomicAdd(pr + 2048 + ((nb * 4 + j) * 32 + lane) + (off & 0), 0u);
        unsigned long long t2 = c64();
        tb += (t1 - t0) / 4; tc += (t2 - t1) / 4; nb++;
        if (off == 0x7fffffffu) out[0] = off;
      }
    }
    if (lane == 0) { out[blockIdx.x * 8 + 2] = nb ? tb / nb : 0; out[blockIdx.x * 8 + 3] = nb ? tc / nb : 0; }
  } else if (warp == 1 && lane < 8) {
    while (atomicAdd(&started, 0) == 0) { }
    unsigned long long ta = 0, td = 0; int na = 0;
    for (int r = 0; r < 8; r++) {
      uint32_t off = 0;
      unsigned long long t0 = c64();
      for (int j = 0; j < 4; j++) off += ldcg(pr + ((r * 4 + j) * 32 + lane) + off);
      unsigned long long t1 = c64();
      for (int j = 0; j < 4; j++) off += atomicAdd(pr + 3072 + ((r * 4 + j) * 32 + lane) + (off & 0), 0u);
      unsigned long long t2 = c64();
      ta += (t1 - t0) / 4; td += (t2 - t1) / 4; na++;
      if (off == 0x7fffffffu) out[1] = off;
      unsigned long long tw = c64(); while (c64() - tw < 3000) { }
    }
    if (lane == 0) { out[blockIdx.x * 8 + 0] = ta / na; out[blockIdx.x * 8 + 1] = td / na; }
  }
  __syncthreads();
  if (warp == 0 && lane == 0) {   // drain
    for (int s = 0; s < ns && s < niter; s++) {
      const int last = ((niter - 1 - s) / ns) * ns + s;
      const unsigned par = (last / ns) & 1;
      const unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
      asm volatile("{ .reg .pred P; W2: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W2; }" :: "r"(b), "r"(par) : "memory");
    }
  }
}
void run(torch::Tensor w, torch::Tensor p, torch::Tensor out, int64_t smem, int64_t niter, int64_t ns) {
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  k<<<132, 256, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(), (uint32_t*)p.data_ptr(),
      (unsigned long long*)out.data_ptr(), (int)niter, (int)ns);
}
'''
m = load_inline("moe_tmawarp_v1", cpp_sources="void run(torch::Tensor w, torch::Tensor p, torch::Tensor out, int64_t smem, int64_t niter, int64_t ns);",
                cuda_sources=CU, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
NITER = 96
w = torch.randint(0, 255, (132 * NITER * 16384,), dtype=torch.uint8, device=dev)  # ~208 MB DRAM stream source
p = torch.zeros(132 * 4096, dtype=torch.int32, device=dev)
out = torch.zeros(132 * 8, dtype=torch.int64, device=dev)
flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.float32, device=dev)
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for ns in (3, 6, 12):
        res = []
        for rep in range(5):
            flush.fill_(1.0); p.add_(0); torch.cuda.synchronize()  # probe lines back in L2 (written after the flush)
            out.zero_()
            m.run(w, p, out, 200 * 1024, NITER, ns)
            torch.cuda.synchronize()
            o = out.view(132, 8).cpu()
            res.append([statistics.median(o[:, i].tolist()) for i in range(4)])
        med = [statistics.median(r[i] for r in res) for i in range(4)]
        print(f"ns {ns:2d} ({ns * 16} KB in flight): clean warp ld.cg {med[0]:6.0f} atom {med[1]:6.0f} | "
              f"TMA warp ld.cg {med[2]:6.0f} atom {med[3]:6.0f} cycles/op", flush=True)
