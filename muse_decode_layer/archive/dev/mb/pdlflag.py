"""Kernel-boundary latency: PDL griddepcontrol.wait vs a completion counter (predecessor CTAs red.release at exit, the
dependent polls ld.acquire), inside a CUDA graph as the judge replays it. Kernel A (G CTAs) streams `stream_kb` KB per CTA
through a TMA ring (cold L2) or just spins `spin_us`, stamps its exit; kernel B (G CTAs, PDL-launched; A triggers
launch_dependents at entry) stamps when its wait returns. Reports median(B wait return) - max(A exit) and - median(A exit).
Modes: 0 PDL wait; 1 flag poll (no griddepcontrol.wait); 2 flag poll + lane-0 only; 3 PDL wait with A triggering at exit.
usage (container): python dev/mb/pdlflag.py          pf_main(log, name) is embedded in H200 probes (dev/make_pfprobe.py)."""
import os

PF_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ unsigned long long pf_aexit[256], pf_bwait[256], pf_bentry[256];
__device__ int pf_cnt[64];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mwait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n.reg .pred P;\nW_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory"); }
__global__ void __launch_bounds__(128, 1) pf_a(const char* __restrict__ p, long bpc, int nslot, int slot, int spin_us, int trig_exit, int gen) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) uint64_t bar[16];
  if (threadIdx.x == 0) {
    for (int i = 0; i < 16; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&bar[i])));
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (!trig_exit) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (threadIdx.x == 0) {
    const unsigned long long t0 = gt();
    if (bpc > 0) {
      const char* base = p + (size_t)blockIdx.x * bpc;
      const int n = (int)(bpc / slot);
      for (int i = 0; i < n; i++) {
        const int s = i % nslot;
        if (i >= nslot) mwait(su(&bar[s]), ((i / nslot) - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&bar[s])), "r"(slot) : "memory");
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(su(sm + s * slot)), "l"(base + (size_t)i * slot), "r"(slot), "r"(su(&bar[s])) : "memory");
      }
      for (int i = (n > nslot ? n - nslot : 0); i < n; i++) mwait(su(&bar[i % nslot]), (i / nslot) & 1);
    }
    while (gt() - t0 < (unsigned long long)spin_us * 1000ull) { }
    // a result write the dependent must see
    ((volatile int*)pf_cnt)[32 + (blockIdx.x & 15)] = gen;
    __threadfence();
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(&pf_cnt[0]) : "memory");
    pf_aexit[blockIdx.x] = gt();
  }
  __syncthreads();
  if (trig_exit) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__global__ void __launch_bounds__(128, 1) pf_b(int mode, int target) {
  if (threadIdx.x == 0) pf_bentry[blockIdx.x] = gt();
  if (mode == 0 || mode == 3) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  } else {
    if (threadIdx.x == 0) {
      int v;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(&pf_cnt[0]) : "memory"); } while (v < target);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    pf_bwait[blockIdx.x] = gt();
    // consume the predecessor's result (visibility check)
    const int g = ((volatile int*)pf_cnt)[32 + (blockIdx.x & 15)];
    if (g == -12345) pf_bwait[blockIdx.x] = 0;
  }
}
void pf_run(torch::Tensor buf, int64_t G, int64_t bpc, int64_t nslot, int64_t slot, int64_t spin_us, int64_t mode, int64_t target, int64_t gen) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = (int)(nslot * slot);
  cudaFuncSetAttribute(pf_a, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  pf_a<<<(int)G, 128, smem, st>>>((const char*)buf.data_ptr(), (long)bpc, (int)nslot, (int)slot, (int)spin_us, mode == 3 ? 1 : 0, (int)gen);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((int)G); cfg.blockDim = dim3(128); cfg.dynamicSmemBytes = 0; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, pf_b, (int)mode, (int)target);
}
void pf_reset() { static int z[64]; cudaMemcpyToSymbol(pf_cnt, z, sizeof(z)); }
std::vector<double> pf_res(int64_t G) {
  static unsigned long long a[256], b[256], e[256];
  cudaMemcpyFromSymbol(a, pf_aexit, sizeof(a)); cudaMemcpyFromSymbol(b, pf_bwait, sizeof(b)); cudaMemcpyFromSymbol(e, pf_bentry, sizeof(e));
  std::vector<unsigned long long> av(a, a + G), bv(b, b + G), ev(e, e + G);
  std::sort(av.begin(), av.end()); std::sort(bv.begin(), bv.end()); std::sort(ev.begin(), ev.end());
  const double amax = (double)av[G - 1], amed = (double)av[G / 2], bmed = (double)bv[G / 2], bmax = (double)bv[G - 1], bmin = (double)bv[0];
  return {(bmed - amax) / 1e3, (bmed - amed) / 1e3, (bmax - amax) / 1e3, (bmin - amax) / 1e3, ((double)ev[G / 2] - amax) / 1e3, (amax - (double)av[0]) / 1e3};
}
"""
PF_CPP = ("void pf_run(torch::Tensor buf, int64_t G, int64_t bpc, int64_t nslot, int64_t slot, int64_t spin_us, int64_t mode, int64_t target, int64_t gen);\n"
          "void pf_reset();\nstd::vector<double> pf_res(int64_t G);")


def pf_main(log=print, name="pdlflag_mb", reps=7):
    import torch, statistics
    from torch.utils.cpp_extension import load_inline
    m = load_inline(name, cpp_sources=PF_CPP, cuda_sources=PF_SRC, functions=["pf_run", "pf_reset", "pf_res"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    dev = "cuda"
    G = 132
    buf = torch.ones(G * (4 << 20) + (1 << 20), dtype=torch.uint8, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    # (label, bpc bytes, nslot, slot, spin_us): spin-only; streaming at the knee (48 KB/SM); streaming deep (192 KB/SM)
    loads = [("spin 10us", 0, 1, 8192, 10), ("stream 2MB/CTA knee48K", 2 << 20, 6, 8192, 0), ("stream 2MB/CTA deep192K", 2 << 20, 6, 32768, 0)]
    modes = [(0, "PDL wait (trigger at entry)"), (3, "PDL wait (trigger at exit)"), (1, "flag poll")]
    for lab, bpc, nslot, slot, spin in loads:
        for mode, mlab in modes:
            vals = []
            gen = 0
            for r in range(reps):
                gen += 1
                m.pf_reset()
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    m.pf_run(buf, G, bpc, nslot, slot, spin, mode, G, gen)
                torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
                m.pf_reset(); torch.cuda.synchronize()
                with torch.cuda.graph(g):
                    m.pf_run(buf, G, bpc, nslot, slot, spin, mode, G, gen)
                m.pf_reset(); torch.cuda.synchronize()
                flush.sum(); torch.cuda.synchronize()
                g.replay(); torch.cuda.synchronize()
                vals.append(m.pf_res(G))
            med = [statistics.median(v[i] for v in vals) for i in range(6)]
            log(f"PF {lab:26s} {mlab:28s}: B wait-return (med CTA) - A last exit {med[0]:6.2f} us | - A med exit {med[1]:6.2f} | "
                f"B last {med[2]:6.2f} first {med[3]:6.2f} | B entry (med) - A last exit {med[4]:6.2f} | A exit spread {med[5]:5.2f}")
    del buf, flush


if __name__ == "__main__":
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    pf_main()
