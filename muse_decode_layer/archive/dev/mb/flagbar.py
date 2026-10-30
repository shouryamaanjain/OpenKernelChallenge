"""Grid barrier cost among G streaming CTAs: (a) one counter (red.release.add + ld.acquire poll, as in qprobe),
(b) flag array (each CTA st.release its own 128-B line; CTA 0 polls all lines with one round of loads, then st.release a
release word that every CTA polls). Each CTA streams `pre_kb` KB through a TMA ring before arriving (kept in flight:
issued, not waited) and keeps issuing after. Reports median(release seen) - max(arrival) and - median(arrival) per mode,
for in-flight depths 0 / 48 / 108 KB per SM. usage (container): python dev/mb/flagbar.py"""
import os

FB_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ unsigned long long fb_arr[256], fb_rel[256];
__device__ int fb_flags[256 * 32];   // one 128-B line per CTA
__device__ int fb_cnt, fb_go;
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void st_rel(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__global__ void __launch_bounds__(64, 1) fb_kern(const char* __restrict__ p, long bpc, int nslot, int slot, int mode, int gen, int G) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) uint64_t bar[32];
  const int tid = threadIdx.x;
  if (tid == 0) {
    for (int i = 0; i < 32; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&bar[i])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const char* base = p + (size_t)blockIdx.x * bpc;
  const int n = bpc > 0 ? (int)(bpc / slot) : 0;
  int i = 0;
  if (tid == 0) {
    // stream: issue the ring (in flight), then arrive
    for (; i < n && i < nslot; i++) {
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&bar[i])), "r"(slot) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(su(sm + i * slot)), "l"(base + (size_t)i * slot), "r"(slot), "r"(su(&bar[i])) : "memory");
    }
    const unsigned long long t0 = gt();
    while (gt() - t0 < (unsigned long long)((blockIdx.x * 7919) % 1000)) { }
    fb_arr[blockIdx.x] = gt();
    if (mode == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(&fb_cnt) : "memory");
      while (ld_acq(&fb_cnt) < gen * G) { }
    } else {
      st_rel(&fb_flags[blockIdx.x * 32], gen);
      if (blockIdx.x != 0) { while (ld_acq(&fb_go) < gen) { } }
    }
  }
  if (mode == 1 && blockIdx.x == 0) {
    __syncthreads();   // thread 0 has published its own flag
    for (int c = 1 + tid; c < G; c += 64) { while (ld_acq(&fb_flags[c * 32]) < gen) { } }
    __syncthreads();
    if (tid == 0) st_rel(&fb_go, gen);
  }
  if (tid == 0) {
    fb_rel[blockIdx.x] = gt();
    for (; i < n; i++) {
      const int s = i % nslot;
      asm volatile("{\n.reg .pred P;\nW_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W_%=;\n}\n" :: "r"(su(&bar[s])), "r"(((i / nslot) - 1) & 1) : "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&bar[s])), "r"(slot) : "memory");
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(su(sm + s * slot)), "l"(base + (size_t)i * slot), "r"(slot), "r"(su(&bar[s])) : "memory");
    }
    for (int j = (n > nslot ? n - nslot : 0); j < n; j++)
      asm volatile("{\n.reg .pred P;\nW_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W_%=;\n}\n" :: "r"(su(&bar[j % nslot])), "r"((j / nslot) & 1) : "memory");
  }
}
void fb_run(torch::Tensor buf, int64_t G, int64_t bpc, int64_t nslot, int64_t slot, int64_t mode, int64_t gen) {
  const int smem = (int)(nslot * slot);
  cudaFuncSetAttribute(fb_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  fb_kern<<<(int)G, 64, smem, at::cuda::getCurrentCUDAStream()>>>((const char*)buf.data_ptr(), (long)bpc, (int)nslot, (int)slot, (int)mode, (int)gen, (int)G);
}
void fb_reset() { static int z[256 * 32]; cudaMemcpyToSymbol(fb_flags, z, sizeof(z)); int zz = 0; cudaMemcpyToSymbol(fb_cnt, &zz, 4); cudaMemcpyToSymbol(fb_go, &zz, 4); }
std::vector<double> fb_res(int64_t G) {
  static unsigned long long a[256], r[256];
  cudaMemcpyFromSymbol(a, fb_arr, sizeof(a)); cudaMemcpyFromSymbol(r, fb_rel, sizeof(r));
  std::vector<unsigned long long> av(a, a + G), rv(r, r + G);
  std::sort(av.begin(), av.end()); std::sort(rv.begin(), rv.end());
  return {((double)rv[G / 2] - (double)av[G - 1]) / 1e3, ((double)rv[G / 2] - (double)av[G / 2]) / 1e3, ((double)rv[G - 1] - (double)av[G - 1]) / 1e3, ((double)av[G - 1] - (double)av[0]) / 1e3};
}
"""
FB_CPP = ("void fb_run(torch::Tensor buf, int64_t G, int64_t bpc, int64_t nslot, int64_t slot, int64_t mode, int64_t gen);\n"
          "void fb_reset();\nstd::vector<double> fb_res(int64_t G);")


def fb_main(log=print, name="flagbar_mb", reps=7):
    import torch, statistics
    from torch.utils.cpp_extension import load_inline
    m = load_inline(name, cpp_sources=FB_CPP, cuda_sources=FB_SRC, functions=["fb_run", "fb_reset", "fb_res"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    dev = "cuda"
    G = 132
    buf = torch.ones(G * (2 << 20) + (1 << 20), dtype=torch.uint8, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    loads = [("no stream", 0, 1, 8192), ("48 KB/SM in flight", 2 << 20, 6, 8192), ("108 KB/SM in flight", 2 << 20, 3, 36864)]
    for lab, bpc, nslot, slot in loads:
        for mode, mlab in ((0, "one counter"), (1, "flag array")):
            vals = []
            for r in range(reps):
                m.fb_reset(); torch.cuda.synchronize()
                flush.sum(); torch.cuda.synchronize()
                m.fb_run(buf, G, bpc, nslot, slot, mode, 1)
                torch.cuda.synchronize()
                vals.append(m.fb_res(G))
            med = [statistics.median(v[i] for v in vals) for i in range(4)]
            log(f"FB {lab:20s} {mlab:12s}: release seen (med CTA) - last arrival {med[0]:5.2f} us | - med arrival {med[1]:5.2f} | last CTA {med[2]:5.2f} | arrival spread {med[3]:4.2f}")
    del buf, flush


if __name__ == "__main__":
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    fb_main()
