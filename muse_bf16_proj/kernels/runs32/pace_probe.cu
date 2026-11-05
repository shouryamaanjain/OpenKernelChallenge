// pace probe: can progress-based pacing shrink the small-m stream's CTA loop-end spread? Every warp streams KU units of
// 1536 B (stream order [KU][G][1536], as rd's units) with a register double buffer (rd ST = 1) and per-unit ALU work.
// MODE 0: static. MODE 1: warp 0 of each CTA publishes its unit count (tagged with the call epoch) after every unit; a
// monitor warp re-reads all CTAs' counts every PE ns and, when this CTA is more than TH units ahead of the mean of the
// CTAs that published, sets a CTA flag; every streaming warp sleeps SL ns before its next prefetch while the flag is set
// (fast CTAs yield DRAM queue slots to the slow ones). The last CTA out bumps the epoch (graph replays need no host work). Per-CTA end stamps in tl[].
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <stdint.h>

namespace pace {
#define DEV __device__ __forceinline__
DEV uint4 ldg(const void* p) {
  uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
template <int ALU> DEV uint32_t work(uint32_t acc, uint4 a, uint4 b, uint4 c) {
  acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w;
#pragma unroll
  for (int i = 0; i < ALU; i++) acc = __byte_perm(acc, acc >> 3, 0x5140 + i) ^ (acc << 5);
  return acc;
}
template <int NW, int MODE, int ALU>
__global__ void __launch_bounds__((NW + 1) * 32, 1) kern(const uint8_t* __restrict__ w, uint32_t* __restrict__ out, int* __restrict__ prog,
                                                   int* __restrict__ ctl, long long* __restrict__ tl, int KU, int PE, int TH, int SL) {
  __shared__ int flag, own, fin, ep_s;
  __shared__ uint32_t red[NW][32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int G = gridDim.x * NW, gw = blockIdx.x * NW + warp;
  const size_t stride = (size_t)G * 1536;
  long long t_;
  if (threadIdx.x == 0) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));
    tl[blockIdx.x * 4 + 0] = t_;
    flag = 0; own = 0; fin = 0;
    ep_s = MODE == 1 ? *(volatile int*)ctl : 0;
  }
  __syncthreads();
  const int ep = ep_s;
  if (warp == NW) {
    // monitor warp (MODE 1): mean progress of the CTAs that published this call vs this CTA's; sets the yield flag
    if constexpr (MODE == 1) {
      // stops watching 3 units before this CTA's end (a sleeping monitor would delay the CTA's exit)
      while (!*(volatile int*)&fin && *(volatile int*)&own < KU - 3) {
        int s = 0, cnt = 0;
        for (int c = lane; c < (int)gridDim.x; c += 32) {
          int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(prog + c * 8) : "memory");
          const bool cur = (v >> 16) == ep;
          s += cur ? (v & 0xFFFF) : 0; cnt += cur ? 1 : 0;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); cnt += __shfl_xor_sync(0xffffffffu, cnt, o); }
        const int me = *(volatile int*)&own;
        if (lane == 0) *(volatile int*)&flag = (cnt > 0 && me * cnt > s + TH * cnt) ? 1 : 0;
        __nanosleep(PE);
      }
      if (lane == 0) *(volatile int*)&flag = 0;
    }
    return;
  }
  const uint8_t* base = w + (size_t)gw * 1536 + lane * 16;
  uint4 c0 = ldg(base), c1 = ldg(base + 512), c2 = ldg(base + 1024);
  uint32_t acc = 0;
  for (int n = 0; n < KU; n++) {
    uint4 n0 = c0, n1 = c1, n2 = c2;
    if (n + 1 < KU) {
      if constexpr (MODE >= 1) { if (*(volatile int*)&flag) __nanosleep(SL); }
      const uint8_t* p = base + (size_t)(n + 1) * stride; n0 = ldg(p); n1 = ldg(p + 512); n2 = ldg(p + 1024);
    }
    acc = work<ALU>(acc, c0, c1, c2);
    c0 = n0; c1 = n1; c2 = n2;
    if constexpr (MODE >= 1) {
      if (warp == 0 && lane == 0) {
        *(volatile int*)&own = n + 1;
        asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(prog + blockIdx.x * 8), "r"((ep << 16) | (n + 1)) : "memory");
      }
    }
  }
  if (threadIdx.x == 0) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tl[blockIdx.x * 4 + 1] = t_; }
  red[warp][lane] = acc;
  asm volatile("bar.sync 1, %0;" :: "n"(NW * 32) : "memory");
  if (warp == 0) {
    uint32_t s = 0;
#pragma unroll
    for (int q = 0; q < NW; q++) s += red[q][lane];
    out[(size_t)blockIdx.x * 32 + lane] = s;
  }
  if constexpr (MODE >= 1) {
    if (threadIdx.x == 0) *(volatile int*)&fin = 1;
  }
  if constexpr (MODE == 1) {
    if (threadIdx.x == 0) {
      __threadfence();
      const int done = atomicAdd(ctl + 1, 1);
      if (done == (int)gridDim.x - 1) { ctl[1] = 0; ctl[0] = (ctl[0] + 1) & 0x7FFF; __threadfence(); }
    }
  }
  if (threadIdx.x == 0) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_)); tl[blockIdx.x * 4 + 2] = t_; }
}
}  // namespace pace

#define PACE_LIST(X) X(16, 0, 10) X(16, 1, 10) X(16, 2, 10)

int64_t pace_run(torch::Tensor w, torch::Tensor out, torch::Tensor prog, torch::Tensor ctl, torch::Tensor tl, int64_t ctas, int64_t nw,
                 int64_t mode, int64_t alu, int64_t ku, int64_t pe, int64_t th, int64_t sl) {
  auto st = at::cuda::getCurrentCUDAStream();
#define X(nw_, mode_, alu_)                                                                                            \
  if (nw == nw_ && mode == mode_ && alu == alu_) {                                                                    \
    pace::kern<nw_, mode_, alu_><<<(unsigned)ctas, (nw_ + (mode_ ? 1 : 0)) * 32, 0, st>>>((const uint8_t*)w.data_ptr(), (uint32_t*)out.data_ptr(), \
        (int*)prog.data_ptr(), (int*)ctl.data_ptr(), (long long*)tl.data_ptr(), (int)ku, (int)pe, (int)th, (int)sl);  \
    return 0;                                                                                                          \
  }
  PACE_LIST(X)
#undef X
  return -1;
}
