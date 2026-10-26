# Per-SM streaming bandwidth: TMA bulk copies (one producer thread, D slots of S bytes) vs per-warp cp.async rings
# (NW warps, R units of 1536 B in flight each) vs LDG. n CTAs (1/SM), each streams `per` bytes into shared memory.
import sys, statistics, fcntl, torch
from torch.utils.cpp_extension import load_inline
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) { asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory"); }
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
DEV void cp16(uint32_t dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
// mode 0: TMA bulk, slot S bytes, D slots, consumer = 1 warp that waits each slot and releases it (no data use)
template <int S, int D>
__global__ void __launch_bounds__(64, 1) kt(const uint8_t* __restrict__ src, size_t per, long long* clk) {
  extern __shared__ __align__(128) uint8_t sm[];
  __shared__ __align__(8) uint64_t full[D], empty[D];
  const int tid = threadIdx.x;
  if (tid == 0) { for (int i = 0; i < D; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), 1); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  const uint8_t* base = src + (size_t)blockIdx.x * per;
  const int n = (int)(per / S);
  long long t0 = clock64();
  if (tid == 32) {
    for (int j = 0; j < n; j++) {
      const int s = j % D;
      if (j >= D) mbar_wait(s2u(&empty[s]), ((j / D) - 1) & 1);
      mbar_expect_tx(s2u(&full[s]), S);
      bulk_g2s(s2u(sm + s * S), base + (size_t)j * S, S, s2u(&full[s]));
    }
  } else if (tid == 0) {
    for (int j = 0; j < n; j++) {
      const int s = j % D;
      mbar_wait(s2u(&full[s]), (j / D) & 1);
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(s2u(&empty[s])) : "memory");
    }
    clk[blockIdx.x] = clock64() - t0;
  }
}
// mode 1: per-warp cp.async rings, NW warps, R units (1536 B) in flight per warp
template <int NW, int R>
__global__ void __launch_bounds__(NW * 32, 1) kc(const uint8_t* __restrict__ src, size_t per, long long* clk) {
  extern __shared__ __align__(128) uint8_t sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint8_t* base = src + (size_t)blockIdx.x * per;
  const int n = (int)(per / 1536);
  const uint32_t ring = s2u(sm) + warp * R * 1536 + lane * 16;
  long long t0 = clock64();
  uint32_t acc = 0;
  int issued = 0;
  for (int r = 0; r < R; r++) {
    const int u = warp + r * NW;
    if (u < n) { const uint8_t* p = base + (size_t)u * 1536 + lane * 16; cp16(ring + r * 1536, p); cp16(ring + r * 1536 + 512, p + 512); cp16(ring + r * 1536 + 1024, p + 1024); }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  for (int i = 0; ; i++) {
    const int u = warp + i * NW;
    if (u >= n) break;
    asm volatile("cp.async.wait_group %0;" :: "n"(R - 1) : "memory");
    uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(ring + (i % R) * 1536)); acc ^= v;
    const int u2 = warp + (i + R) * NW;
    if (u2 < n) { const uint8_t* p = base + (size_t)u2 * 1536 + lane * 16; const uint32_t d = ring + (i % R) * 1536; cp16(d, p); cp16(d + 512, p + 512); cp16(d + 1024, p + 1024); }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) clk[blockIdx.x] = clock64() - t0;
  if (acc == 0x12345678u) clk[0] = 0;
}
void run(torch::Tensor src, torch::Tensor clk, int64_t mode, int64_t a, int64_t b, int64_t n, int64_t per) {
  auto st = at::cuda::getCurrentCUDAStream();
#define KT(s, d) if (mode == 0 && a == s && b == d) { auto kf = kt<s, d>; cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, s * d); kf<<<n, 64, s * d, st>>>(src.data_ptr<uint8_t>(), (size_t)per, (long long*)clk.data_ptr()); return; }
#define KC(nw, r) if (mode == 1 && a == nw && b == r) { auto kf = kc<nw, r>; cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, nw * r * 1536); kf<<<n, nw * 32, nw * r * 1536, st>>>(src.data_ptr<uint8_t>(), (size_t)per, (long long*)clk.data_ptr()); return; }
  KT(6144, 16) KT(6144, 24) KT(12288, 9) KT(12288, 16) KT(24576, 8) KT(3072, 32)
  KC(16, 3) KC(16, 4) KC(8, 6) KC(16, 6)
  TORCH_CHECK(false, "no inst");
}
"""
ext = load_inline("bwt1", cpp_sources="void run(torch::Tensor src, torch::Tensor clk, int64_t mode, int64_t a, int64_t b, int64_t n, int64_t per);",
                  cuda_sources=SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
per = 384 * 1536      # 576 KB per CTA
src = torch.randint(0, 255, (132 * per,), dtype=torch.uint8, device='cuda')
clk = torch.zeros(132, dtype=torch.int64, device='cuda')
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
cfgs = [(0, 6144, 16), (0, 6144, 24), (0, 12288, 9), (0, 12288, 16), (0, 24576, 8), (0, 3072, 32), (1, 16, 3), (1, 16, 4), (1, 8, 6), (1, 16, 6)]
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for n in (16, 32, 64, 132):
        row = []
        for mode, a, b in cfgs:
            ts = []
            for rep in range(5):
                FL.sum(); torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); ext.run(src, clk, mode, a, b, n, per); e1.record(); torch.cuda.synchronize()
                ts.append(e0.elapsed_time(e1) * 1e3)
            t = statistics.median(ts)
            row.append(f"{'tma' if mode == 0 else 'cpa'}({a},{b}) {per / t / 1e3:5.1f}")
        print(f"n={n:3d} GB/s per SM: " + " | ".join(row), flush=True)
