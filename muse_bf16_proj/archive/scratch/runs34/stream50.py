# Is the ~33-44 GB/s per-CTA ceiling of our TMA-ring kernels a cap on DRAM-sourced TMA bytes in flight (separate
# from the LSU / cp.async path)? Pure streams of a cold buffer into a shared-memory ring, consumers only wait / release:
#   mode 0: TMA bulk ring (one producer thread, every slot a cp.async.bulk)
#   mode 1: cp.async ring (one producer warp, 16 B per lane copy, cp.async.mbarrier.arrive.noinc)
#   mode 2: hybrid (even chunks by TMA, odd chunks by the cp.async warp; both producers run concurrently)
#   mode 3: LDG reference (every thread 8 x 16 B loads in flight into registers)
# Per-CTA GB/s at reduced grids = the H200 per-CTA regime (scratch/runs34/percta.py note); full grid for reference.
#   python scratch/runs34/tmacap.py      (container; takes the GPU lock)
import fcntl, statistics, torch, os
from torch.utils.cpp_extension import load_inline
CUDA = r'''
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(ph) : "memory");
}
DEV void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(bar) : "memory"); }
// C = chunk bytes, NS = slots; 4 consumer warps + producer warp(s)
template <int MODE>
__global__ void __launch_bounds__(192, 1) ring(const uint8_t* __restrict__ w, size_t per_cta, int C, int NS, float* out) {
  extern __shared__ __align__(128) uint8_t sm[];
  uint64_t* full = (uint64_t*)sm; uint64_t* empty = full + 64;
  uint8_t* buf = sm + 1024;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint8_t* src = w + (size_t)blockIdx.x * per_cta;
  const int n = (int)(per_cta / C);
  if (MODE == 3) {   // LDG reference: 192 threads x 8 x 16 B in flight
    float acc = 0.f;
    const int4* p = (const int4*)src; const size_t n16 = per_cta / 16;
    for (size_t i = tid; i < n16; i += 192 * 8) {
      int4 v[8];
#pragma unroll
      for (int u = 0; u < 8; u++) { size_t j = i + (size_t)u * 192; v[u] = j < n16 ? __ldcs(p + j) : make_int4(0, 0, 0, 0); }
#pragma unroll
      for (int u = 0; u < 8; u++) acc += __int_as_float(v[u].x ^ v[u].w);
    }
    if (acc == 12345.f) out[0] = acc;
    return;
  }
  if (tid == 0) {
    for (int s = 0; s < NS; s++) {
      const bool by_cp = MODE == 1 || (MODE == 2 && (s & 1));
      mbar_init(s2u(&full[s]), by_cp ? 32 : 1); mbar_init(s2u(&empty[s]), 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp == 4 && MODE >= 4) {   // modes 4 / 5 / 6: TMA ring with 2 / 4 / 8 producer lanes (lane i: chunks j = i mod NP)
    constexpr int NP = MODE == 4 ? 2 : MODE == 5 ? 4 : 8;
    if (lane >= NP) return;
    for (int j = lane; j < n; j += NP) {
      const int s = j % NS;
      if (j >= NS) mbar_wait(s2u(&empty[s]), ((j / NS) - 1) & 1);
      mbar_expect_tx(s2u(&full[s]), C);
      bulk(s2u(buf + (size_t)s * C), src + (size_t)j * C, C, s2u(&full[s]));
    }
    return;
  }
  if (warp == 4) {   // TMA producer (modes 0, 2): even chunks in mode 2
    if (MODE == 1 || lane != 0) return;
    for (int j = (MODE == 2 ? 0 : 0); j < n; j += (MODE == 2 ? 2 : 1)) {
      const int s = j % NS;
      if (j >= NS) mbar_wait(s2u(&empty[s]), ((j / NS) - 1) & 1);
      mbar_expect_tx(s2u(&full[s]), C);
      bulk(s2u(buf + (size_t)s * C), src + (size_t)j * C, C, s2u(&full[s]));
    }
    return;
  }
  if (warp == 5) {   // cp.async producer (modes 1, 2): odd chunks in mode 2
    if (MODE == 0 || MODE >= 4) return;
    for (int j = (MODE == 2 ? 1 : 0); j < n; j += (MODE == 2 ? 2 : 1)) {
      const int s = j % NS;
      if (j >= NS) mbar_wait(s2u(&empty[s]), ((j / NS) - 1) & 1);
      const uint32_t d = s2u(buf + (size_t)s * C);
      for (int o = lane * 16; o < C; o += 512) cp16(d + o, src + (size_t)j * C + o);
      cp_arrive(s2u(&full[s]));
    }
    return;
  }
  float acc = 0.f;   // consumers: wait, touch one word, release
  for (int j = 0; j < n; j++) {
    const int s = j % NS;
    mbar_wait(s2u(&full[s]), (j / NS) & 1);
    acc += *(const float*)(buf + (size_t)s * C + lane * 4);
    __syncwarp();
    if (lane == 0) mbar_arrive(s2u(&empty[s]));
  }
  if (acc == 12345.f) out[0] = acc;
}
void run(torch::Tensor w, int64_t grid, int64_t per_cta, int64_t C, int64_t NS, int64_t mode, torch::Tensor out) {
  const int smem = 1024 + (int)(C * NS);
  auto st = at::cuda::getCurrentCUDAStream();
#define L(M) { cudaFuncSetAttribute(ring<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
               ring<M><<<(unsigned)grid, 192, smem, st>>>((const uint8_t*)w.data_ptr(), (size_t)per_cta, (int)C, (int)NS, out.data_ptr<float>()); }
  if (mode == 0) L(0) else if (mode == 1) L(1) else if (mode == 2) L(2) else if (mode == 3) L(3) else if (mode == 4) L(4) else if (mode == 5) L(5) else L(6)
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "launch");
}
'''
ext = load_inline("tmacap2", cpp_sources="void run(torch::Tensor w, int64_t grid, int64_t per_cta, int64_t C, int64_t NS, int64_t mode, torch::Tensor out);",
                  cuda_sources=CUDA, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    TOT = int(os.environ.get("TOTMB", "256")) << 20
    w = torch.randint(0, 255, (TOT,), dtype=torch.uint8, device='cuda')
    out = torch.zeros(1, device='cuda')
    fl = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
    def t_of(fn, reps=21):
        ts = []
        for r in range(reps):
            fl.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1e3)
        return statistics.median(ts)
    names = {0: "TMA ring", 1: "cp.async ring", 2: "hybrid TMA+cp", 3: "LDG ref", 4: "TMA 2 lanes", 5: "TMA 4 lanes", 6: "TMA 8 lanes"}
    import os
    CFG = [tuple(int(v) for v in c.split('x')) for c in os.environ.get('CFG', '6144x8,12288x8,12288x16,24576x8').split(',')]
    MODES = [int(v) for v in os.environ.get('MODES', '0,1,2,3').split(',')]
    for grid in [int(g) for g in os.environ.get('GRIDS', '32,64,132').split(',')]:
        per = (TOT // grid) // 24576 * 24576   # <= 2 MB per CTA, whole 48 KB multiples
        for C, NS in CFG:
            row = []
            for mode in MODES:
                if mode == 3 and (C, NS) != CFG[0]: continue
                t = t_of(lambda: ext.run(w, grid, per, C, NS, mode, out))
                row.append(f"{names[mode]} {per / max(t - 1.0, 0.1) / 1e3:6.1f} GB/s/CTA ({t:6.1f} us)")
            print(f"grid {grid:3d} per-CTA {per / 1e6:.2f} MB  C {C // 1024:2d} KB x NS {NS:2d}: " + " | ".join(row), flush=True)
