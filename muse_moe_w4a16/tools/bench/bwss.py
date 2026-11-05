"""Steady-state DRAM read bandwidth on all SMs (cold L2): per-SM TMA streams with `slots` stages in flight; each SM
stamps every stage's completion, and the rate is taken between stage SKIP and the last one (no start-up ramp).
Patterns: 0 = contiguous per SM (the kernel's), 1 = interleaved (SM b reads chunk s*G + b), 2 = per SM contiguous but
2 independent streams (half the slots each, far apart). hint: 0 none, 1 evict_first, 2 evict_last(no), 3 evict_normal.
usage (local): python bench/bwss.py"""
import os, statistics
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ uint64_t pol(int hint) {
  uint64_t p;
  if (hint == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (hint == 3) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void tma(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t p, int hint) {
  if (hint == 0)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
  else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(p) : "memory");
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void stream(const uint8_t* buf, int nst, int stage, int slots, int pattern, int hint, int tsz, unsigned long long* tr) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bars = base + slots * stage;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int G = gridDim.x, b = blockIdx.x;
  if (threadIdx.x == 0) {
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const uint64_t p = pol(hint);
  auto chunk = [&](int i) -> const uint8_t* {
    if (pattern == 1) return buf + ((size_t)i * G + b) * stage;
    if (pattern == 2) { const int h = i & 1; return buf + ((size_t)b * 2 + h) * ((size_t)nst / 2 * stage) + (size_t)(i >> 1) * stage; }
    if (pattern == 3) {  // the W stage: 16 m-tiles x one 1152-B granule, m-tiles 36 KB apart; stage i = granule i % 32 of unit i / 32
      return buf + (size_t)b * nst * stage + (size_t)(i / 32) * 16 * 36864 + (size_t)(i % 32) * 1152;
    }
    return buf + ((size_t)b * nst + i) * stage;
  };
  if (warp == 0 && lane == 0) {
    for (int i = 0; i < nst; i++) {
      const int s = i % slots;
      mbar_wait(bars + (slots + s) * 8, ((i / slots) & 1) ^ 1);
      mbar_expect_tx(bars + s * 8, stage);
      if (pattern == 3) {
        for (int k = 0; k < 16; k++) tma(base + s * stage + k * 1152, chunk(i) + (size_t)k * 36864, 1152, bars + s * 8, p, hint);
      } else {
        for (int off = 0; off < stage; off += tsz) tma(base + s * stage + off, chunk(i) + off, min(tsz, stage - off), bars + s * 8, p, hint);
      }
    }
  } else if (warp == 1 && lane == 0) {
    for (int i = 0; i < nst; i++) {
      const int s = i % slots;
      mbar_wait(bars + s * 8, (i / slots) & 1);
      if (i < 64) tr[b * 64 + i] = gtime();
      mbar_arrive(bars + (slots + s) * 8);
    }
  }
}
void run(torch::Tensor buf, int nst, int stage, int slots, int pattern, int hint, int tsz, torch::Tensor tr) {
  const int smem = slots * stage + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<132, 64, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)buf.data_ptr(), nst, stage, slots, pattern, hint, tsz, (unsigned long long*)tr.data_ptr());
}
"""
CPP = "void run(torch::Tensor buf, int nst, int stage, int slots, int pattern, int hint, int tsz, torch::Tensor tr);"


def build():
    return load_inline("bwss_probe", CPP, cuda_sources=[SRC], functions=["run"], verbose=False,
                       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])


def measure(m, emit=print):
    NB = 64 * 36864  # bytes per SM (64 stages of 36 KB)
    buf = torch.randint(0, 255, (132 * NB + (1 << 20),), dtype=torch.uint8, device="cuda")
    fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    tr = torch.zeros(132 * 64, dtype=torch.int64, device="cuda")
    SKIP = 8
    cfgs = [  # (stage, slots, pattern, hint, tsz)
        (36864, 2, 0, 1, 36864), (36864, 3, 0, 1, 36864), (36864, 4, 0, 1, 36864), (36864, 6, 0, 1, 36864),
        (36864, 4, 0, 0, 36864), (36864, 4, 0, 3, 36864), (36864, 2, 1, 1, 36864), (36864, 4, 1, 1, 36864),
        (36864, 4, 2, 1, 36864), (36864, 4, 0, 1, 9216), (73728, 2, 0, 1, 73728), (18432, 8, 0, 1, 18432),
    ]
    if os.environ.get("BWSS_W"):
        cfgs = [(36864, 4, 0, 1, 36864), (18432, 4, 0, 1, 18432), (18432, 8, 0, 1, 18432), (18432, 4, 3, 1, 1152),
                (18432, 8, 3, 1, 1152), (18432, 6, 3, 1, 1152), (36864, 4, 0, 1, 1152)]
    for stage, slots, pattern, hint, tsz in cfgs:
        nst = NB // stage
        ss, tot = [], []
        for rep in range(5):
            fl.sum(); torch.cuda.synchronize()
            tr.zero_()
            m.run(buf, nst, stage, slots, pattern, hint, tsz, tr)
            torch.cuda.synchronize()
            t = tr.view(132, 64)[:, :min(nst, 64)].double()
            last = min(nst, 64) - 1
            sk = max(1, min(SKIP * 36864 // stage, last - 4))
            # aggregate steady rate: all SMs' bytes between their stage sk and last, over the common window
            # common window [A, B] where every SM is past its ramp and not yet done: bytes completed inside it
            A, B = t[:, sk].max().item(), t[:, last].min().item()
            if B > A:
                inside = ((t > A) & (t <= B)).sum().item()
                ss.append(inside * stage / ((B - A) * 1e-9) / 1e12)
            tot.append(132 * (last + 1) * stage / ((t[:, last].max() - t[:, 0].min()).item() * 1e-9) / 1e12)
        emit(f"bwss stage {stage // 1024:3d}KB x{slots} pat {pattern} hint {hint} tma {tsz // 1024:2d}KB: steady {statistics.median(ss):.3f} TB/s "
             f"(common window), incl. ramp {statistics.median(tot):.3f}")


if __name__ == "__main__":
    import fcntl
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    measure(build())
