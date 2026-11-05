// dyn probe: can dynamic claiming of stream tail units (with a BQ-style u64 fixed-point atomic combine) remove the
// small-m CTA loop-end spread? Every warp owns a "strip part" of KU units of 1536 B (stream order [KU][G][1536], as
// rd's units) and accumulates a per-lane value from them (3 x 16 B per lane + ALU dependent ops ~ decode), then the
// strip part's value goes to out[] (MODE 0: static, the CTA's warps reduce through shared memory and lane values are
// stored directly). MODE 1: units 0 .. KU - T - 1 static; the last T units of EVERY warp form a global pool claimed in
// order through one atomic counter (lane 0 claims, prefetching the next claim); each claimed unit's lane values and the
// owner's static part are added with atom.add.u64 into a per-(warp, lane) word (count in bits 56-63 + biased 2^-24
// fixed-point value); the contribution that completes the count (T + 1) converts and stores, and re-zeroes the word.
// The pool counter is reset by the last CTA to finish (CTA counter), so graph replays need no host work.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <stdint.h>

namespace dyn {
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
DEV unsigned long long enc(uint32_t v) {   // a small positive "partial" from the lane value (timing only)
  return (1ull << 56) + (unsigned long long)(v & 0xFFFFFu);
}

template <int NW, int MODE, int T, int ALU>
__global__ void __launch_bounds__(NW * 32, 1) kern(const uint8_t* __restrict__ w, uint32_t* __restrict__ out,
                                                   unsigned long long* __restrict__ acc64, int* __restrict__ ctl, int KU) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int G = gridDim.x * NW, gw = blockIdx.x * NW + warp;
  const size_t stride = (size_t)G * 1536;
  const uint8_t* base = w + (size_t)gw * 1536 + lane * 16;
  const int KS = MODE == 0 ? KU : KU - T;   // static units of this warp
  uint32_t acc = 0;
  {
    uint4 c0 = ldg(base), c1 = ldg(base + 512), c2 = ldg(base + 1024);
    for (int n = 0; n < KS; n++) {
      uint4 n0 = c0, n1 = c1, n2 = c2;
      if (n + 1 < KS) { const uint8_t* p = base + (size_t)(n + 1) * stride; n0 = ldg(p); n1 = ldg(p + 512); n2 = ldg(p + 1024); }
      acc = work<ALU>(acc, c0, c1, c2);
      c0 = n0; c1 = n1; c2 = n2;
    }
  }
  if constexpr (MODE == 0) {
    __shared__ uint32_t red[NW][32];
    red[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
      uint32_t s = 0;
#pragma unroll
      for (int q = 0; q < NW; q++) s += red[q][lane];
      out[(size_t)blockIdx.x * 32 + lane] = s;
    }
  } else {
    // owner's static part
    {
      const unsigned long long old = atomicAdd(acc64 + (size_t)gw * 32 + lane, enc(acc));
      if ((old >> 56) == (unsigned long long)T) { out[(size_t)gw * 32 + lane] = (uint32_t)(old + enc(acc)); acc64[(size_t)gw * 32 + lane] = 0ull; }
    }
    // tail pool: item i = (unit KS + i / G, warp i % G); claims in order, the next claim prefetched
    const int total = T * G;
    int it = 0;
    if (lane == 0) it = atomicAdd(ctl, 1);
    it = __shfl_sync(0xffffffffu, it, 0);
    while (it < total) {
      int nx = 0;
      if (lane == 0) nx = atomicAdd(ctl, 1);
      const int u = KS + it / G, ow = it % G;
      const uint8_t* p = w + ((size_t)u * G + ow) * 1536 + lane * 16;
      const uint4 a = ldg(p), b = ldg(p + 512), c = ldg(p + 1024);
      const uint32_t v = work<ALU>(0u, a, b, c);
      const unsigned long long old = atomicAdd(acc64 + (size_t)ow * 32 + lane, enc(v));
      if ((old >> 56) == (unsigned long long)T) { out[(size_t)ow * 32 + lane] = (uint32_t)(old + enc(v)); acc64[(size_t)ow * 32 + lane] = 0ull; }
      it = __shfl_sync(0xffffffffu, nx, 0);
    }
    // the last CTA out resets the pool counter for the next call
    __syncthreads();
    if (threadIdx.x == 0) {
      __threadfence();
      const int done = atomicAdd(ctl + 1, 1);
      if (done == (int)gridDim.x - 1) { ctl[0] = 0; ctl[1] = 0; __threadfence(); }
    }
  }
}
}  // namespace dyn

#define DYN_LIST(X) X(16, 0, 1, 10) X(16, 1, 1, 10) X(16, 1, 2, 10) X(32, 0, 1, 10) X(32, 1, 1, 10) X(32, 1, 2, 10)

int64_t dyn_run(torch::Tensor w, torch::Tensor out, torch::Tensor acc64, torch::Tensor ctl, int64_t ctas, int64_t nw, int64_t mode, int64_t t, int64_t alu, int64_t ku) {
  auto st = at::cuda::getCurrentCUDAStream();
#define X(nw_, mode_, t_, alu_)                                                                                       \
  if (nw == nw_ && mode == mode_ && t == t_ && alu == alu_) {                                                         \
    dyn::kern<nw_, mode_, t_, alu_><<<(unsigned)ctas, nw_ * 32, 0, st>>>((const uint8_t*)w.data_ptr(), (uint32_t*)out.data_ptr(), \
        (unsigned long long*)acc64.data_ptr(), (int*)ctl.data_ptr(), (int)ku);                                       \
    return 0;                                                                                                          \
  }
  DYN_LIST(X)
#undef X
  return -1;
}
