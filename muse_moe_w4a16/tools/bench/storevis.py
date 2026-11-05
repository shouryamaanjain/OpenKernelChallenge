"""Store visibility from a streaming SM: every CTA's warp 0 keeps NS x 16 KB TMA bulk copies in flight (DRAM source,
evict_first) unless the CTA is the writer with WSTREAM=0. Writer = CTA 0, warp 1 lane 0: every ~4 us it stamps
globaltimer and publishes value k with MODE (0 st.relaxed.gpu, 1 st.release.gpu, 2 red.release.gpu.add, 3
__threadfence + st.relaxed). Reader = CTA 66 (another SM), warp 1 lane 0: polls the flag with ld.relaxed.gpu and stamps
the time it first sees k. Prints median / p90 of (seen - stamped) per mode and stream depth.
usage: python bench/storevis.py   (takes /work/.gpu.lock)"""
import os, fcntl, statistics
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t ldrel(const uint32_t* p) { uint32_t v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
template <int MODE>
__global__ void __launch_bounds__(128, 1) k(const uint8_t* wsrc, uint32_t* flag, unsigned long long* stamps, int niter, int ns, int wstream, int nmsg) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) unsigned long long bar[16];
  __shared__ volatile int done;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned CH = 16384;
  if (tid == 0) { done = 0; for (int i = 0; i < 16; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared(&bar[i]))); }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  __syncthreads();
  const bool writer = blockIdx.x == 0, reader = blockIdx.x == 66;
  if (warp == 0 && lane == 0 && (!writer || wstream)) {
    unsigned long long pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    const uint8_t* src = wsrc + (size_t)blockIdx.x * niter * CH;
    for (int i = 0; i < niter; i++) {
      const int s = i % ns;
      const unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
      if (i >= ns) {
        const unsigned par = ((i / ns) - 1) & 1;
        asm volatile("{ .reg .pred P; W: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W; }" :: "r"(b), "r"(par) : "memory");
      }
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(b), "r"(CH) : "memory");
      const unsigned dst = (unsigned)__cvta_generic_to_shared(sm + (size_t)s * CH);
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                   :: "r"(dst), "l"(src + (size_t)i * CH), "r"(CH), "r"(b), "l"(pol) : "memory");
    }
    // drain
    for (int s = 0; s < ns; s++) {
      const unsigned b = (unsigned)__cvta_generic_to_shared(&bar[s]);
      int last = -1;
      for (int i = s; i < niter; i += ns) last = i;
      if (last < 0) continue;
      const unsigned par = (last / ns) & 1;
      asm volatile("{ .reg .pred P; W2: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W2; }" :: "r"(b), "r"(par) : "memory");
    }
  }
  if (writer && warp == 1 && lane == 0) {
    unsigned long long t0 = gt();
    while (gt() - t0 < 20000) { }  // let the streams fill
    for (int m = 1; m <= nmsg; m++) {
      const unsigned long long ts = gt();
      if (MODE == 0) asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"((uint32_t)m) : "memory");
      else if (MODE == 1) asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"((uint32_t)m) : "memory");
      else if (MODE == 2) asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(flag), "r"(1u) : "memory");
      else { __threadfence(); asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"((uint32_t)m) : "memory"); }
      stamps[m * 2] = ts;
      const unsigned long long tw = gt();
      while (gt() - tw < 4000) { }
    }
    done = 1;
  }
  if (reader && warp == 1 && lane == 0) {
    for (int m = 1; m <= nmsg; m++) {
      while (ldrel(flag) < (uint32_t)m) { }
      stamps[m * 2 + 1] = gt();
    }
  }
}
void run(torch::Tensor w, torch::Tensor flag, torch::Tensor st, int64_t mode, int64_t smem, int64_t niter, int64_t ns, int64_t wstream, int64_t nmsg) {
  auto f = mode == 0 ? k<0> : mode == 1 ? k<1> : mode == 2 ? k<2> : k<3>;
  cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  f<<<132, 128, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)w.data_ptr(), (uint32_t*)flag.data_ptr(),
      (unsigned long long*)st.data_ptr(), (int)niter, (int)ns, (int)wstream, (int)nmsg);
}
'''
m = load_inline("moe_storevis_v1", cpp_sources="void run(torch::Tensor w, torch::Tensor flag, torch::Tensor st, int64_t mode, int64_t smem, int64_t niter, int64_t ns, int64_t wstream, int64_t nmsg);",
                cuda_sources=CU, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
dev = "cuda"
NITER = 320
w = torch.randint(0, 255, (132 * NITER * 16384,), dtype=torch.uint8, device=dev)
flag = torch.zeros(64, dtype=torch.int32, device=dev)
NM = 24
st = torch.zeros((NM + 1) * 2, dtype=torch.int64, device=dev)
names = {0: "st.relaxed", 1: "st.release", 2: "red.release", 3: "fence+st"}
with open("/work/.gpu.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for ns in (12, 6, 2):
        for wstream in (1, 0):
            line = []
            for mode in (0, 1, 2, 3):
                lat = []
                for rep in range(3):
                    flag.zero_(); st.zero_(); torch.cuda.synchronize()
                    m.run(w, flag, st, mode, 200 * 1024, NITER, ns, wstream, NM)
                    torch.cuda.synchronize()
                    s = st.view(-1, 2).cpu()
                    lat += [int(s[i, 1] - s[i, 0]) for i in range(1, NM + 1) if s[i, 1] > 0 and s[i, 0] > 0]
                lat.sort()
                line.append(f"{names[mode]} {statistics.median(lat):5.0f}/{lat[int(len(lat) * 0.9)]:5.0f}")
            print(f"ns {ns:2d} ({ns * 16:3d} KB/SM) writer {'streams' if wstream else 'idle   '}: " + " | ".join(line) + "  ns med/p90", flush=True)
