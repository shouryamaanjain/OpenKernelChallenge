// agent_router4 micro-benchmarks: (1) per-SM ingress of bulk copies with all bytes in flight (sharing, multicast),
// (2) LDG.128 straight into registers, (3) fp32 red.add tails (K-split partial sums into an FP32 output).
#include <cuda_bf16.h>
#include <cuda.h>
#include <stdint.h>

namespace mb {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV uint64_t gtime() { uint64_t t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV uint32_t smid() { uint32_t r; asm volatile("mov.u32 %0, %%smid;" : "=r"(r)); return r; }

// (1) every CTA copies NCH chunks of CH bytes (one bulk copy each) of region (cta / SH) into shared memory; MC = 1: CTA
// pairs (cluster 2) share a region and each issues half the chunks multicast to both. All copies at t = 0.
// tl[cta * 4 + {0: start, 1: issued, 2: done, 3: smid}]
__global__ void __launch_bounds__(128, 1) ing(const unsigned char* __restrict__ src, long long region, int NCH, int CH, int SH,
                                              int MC, unsigned long long* tl, int* sink, int NI) {
  extern __shared__ __align__(1024) unsigned char smem[];
  __shared__ uint64_t bar;
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  const unsigned char* base = src + (long long)(blockIdx.x / SH) * region;
  if (tid == 0) {
    mbar_init(s2u(&bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (MC) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  } else {
    __syncthreads();
  }
  if (tid == 0) mbar_expect_tx(s2u(&bar), (uint32_t)NCH * CH);
  __syncthreads();
  if ((tid & 31) == 0 && (tid >> 5) < NI) {
    uint32_t rank = 0;
    if (MC) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (int i = tid >> 5; i < NCH; i += NI) {
      const uint32_t dst = s2u(smem + (size_t)i * CH);
      if (!MC) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "l"(base + (size_t)i * CH), "r"(CH), "r"(s2u(&bar)) : "memory");
      } else if ((i & 1) == (int)rank) {
        const uint16_t mask = 3;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                     :: "r"(dst), "l"(base + (size_t)i * CH), "r"(CH), "r"(s2u(&bar)), "h"(mask) : "memory");
      }
    }
  }
  const uint64_t t1 = gtime();
  mbar_wait(s2u(&bar), 0);
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t1; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[NCH * CH - 3] == 0x13) sink[0] = 1;
  }
  if (MC) {   // keep the pair alive until both copies into the partner landed (they did: each waited its own barrier)
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
}

// (2) LDG.128 straight into registers: every thread loads NL x 16 B (all at t = 0) of region (cta / SH), warp-contiguous
// 512 B per load instruction, then xor-folds them.
template <int NL>
__global__ void __launch_bounds__(512, 1) ldg(const uint4* __restrict__ src, long long region16, int SH, unsigned long long* tl, int* sink) {
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  const uint4* base = src + (long long)(blockIdx.x / SH) * region16;
  uint4 v[NL];
#pragma unroll
  for (int i = 0; i < NL; i++) {
    const uint4* p = base + (size_t)i * blockDim.x + tid;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[i].x), "=r"(v[i].y), "=r"(v[i].z), "=r"(v[i].w) : "l"(p));
  }
  uint32_t a = 0;
#pragma unroll
  for (int i = 0; i < NL; i++) a ^= v[i].x ^ v[i].y ^ v[i].z ^ v[i].w;
  const uint64_t t2 = gtime();
  __syncthreads();
  if (a == 0x1234567u) sink[0] = 1;
  if (tid == 0) { tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid(); }
}

// (2b) cp.async 16 B (LDGSTS .cg) into shared memory: blockDim threads, all copies at t = 0, one commit group, wait all.
__global__ void __launch_bounds__(512, 1) cpa(const unsigned char* __restrict__ src, long long region, int bytes, int SH,
                                              unsigned long long* tl, int* sink) {
  extern __shared__ __align__(1024) unsigned char smem[];
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  const unsigned char* base = src + (long long)(blockIdx.x / SH) * region;
  for (int i = tid * 16; i < bytes; i += blockDim.x * 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s2u(smem + i)), "l"(base + i) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[bytes - 3] == 0x13) sink[0] = 1;
  }
}

// (2c) cp.async variants of the rtz copy pattern: every thread copies `bytes / blockDim / 16` chunks of a CTA region of
// R rows x 128 B (row stride RS bytes, R * 128 = bytes), chunk q = row q >> 3, column q & 7 (a warp = 4 rows x 128 B).
// MODE bits: 1 src-size operand (zfill form), 2 128B-swizzled destination, 4 completion by cp.async.mbarrier.arrive.noinc
// per 16 KB stage (else one commit group + wait_group 0), 8 stage-major issue order with 8 stages
__global__ void __launch_bounds__(512, 1) cpv(const unsigned char* __restrict__ src, long long region, int bytes, int RS, int SH,
                                              int MODE, unsigned long long* tl, int* sink) {
  extern __shared__ __align__(1024) unsigned char smem[];
  uint64_t* bars = (uint64_t*)(smem + bytes);   // dynamic: a static __shared__ array would offset the dynamic area
  const int tid = threadIdx.x, nth = blockDim.x;
  const uint64_t t0 = gtime();
  const unsigned char* base = src + (long long)(blockIdx.x / SH) * region;
  const int nst = bytes / 16384;   // 16 KB stages = 128 rows each
  if (tid == 0) { for (int i = 0; i < nst; i++) mbar_init(s2u(&bars[i]), nth); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  for (int sidx = 0; sidx < nst; sidx++) {
    for (int q = tid; q < 1024; q += nth) {
      const int r = q >> 3, c = q & 7, R = sidx * 128 + r;
      const uint32_t dst = s2u(smem + sidx * 16384 + r * 128 + (((MODE & 2) ? (c ^ (r & 7)) : c) << 4));
      const unsigned char* g = base + (size_t)R * RS + c * 16;
      if (MODE & 1) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(g), "r"(16) : "memory");
      else asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(g) : "memory");
    }
    if (MODE & 4) asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(s2u(&bars[sidx])) : "memory");
  }
  if (MODE & 4) {
    for (int sidx = 0; sidx < nst; sidx++) mbar_wait(s2u(&bars[sidx]), 0);
  } else {
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
  }
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[bytes - 3] == 0x13) sink[0] = 1;
  }
}

// (2d) the rtz x pattern: NST stages; stage s = 128 rows x 128 B at column s * 128 B of a [rows, RS bytes] matrix
// (CTA region offset (cta / SH) * region bytes); thread li copies chunk column li & 7 of rows (li >> 3) + i * nth / 8.
// MODE 1: row-major order instead (a warp covers 512 contiguous bytes of one row: 4 stages of that row)
__global__ void __launch_bounds__(512, 1) xpat(const unsigned char* __restrict__ src, long long region, int NST, int RS, int SH,
                                               int MODE, unsigned long long* tl, int* sink) {
  extern __shared__ __align__(1024) unsigned char smem[];
  uint64_t* bars = (uint64_t*)(smem + NST * 16384);
  const int tid = threadIdx.x, nth = blockDim.x;
  const uint64_t t0 = gtime();
  const unsigned char* base = src + (long long)(blockIdx.x / SH) * region;
  if (MODE >= 2) {
    if (tid == 0) { for (int i = 0; i < NST; i++) mbar_init(s2u(&bars[i]), nth); asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
    __syncthreads();
  }
  if (MODE != 1) {
    const int r0 = tid >> 3, c = tid & 7;
    for (int s = 0; s < NST; s++) {
      for (int r = r0; r < 128; r += nth / 8)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s2u(smem + s * 16384 + r * 128 + c * 16)), "l"(base + (size_t)r * RS + s * 128 + c * 16) : "memory");
      if (MODE == 2) asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(s2u(&bars[s])) : "memory");
      if (MODE == 3) asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if (MODE == 3) {   // per-thread in-order completion: wait_group (NST - 1 - s), then a plain arrive
#define XW(n) asm volatile("cp.async.wait_group " #n ";" ::: "memory"); mbar_arrive(s2u(&bars[NST - 1 - n]));
      XW(7) XW(6) XW(5) XW(4) XW(3) XW(2) XW(1) XW(0)
#undef XW
    }
    if (MODE >= 2) {
      for (int s = 0; s < NST; s++) mbar_wait(s2u(&bars[s]), 0);
      const uint64_t t2 = gtime();
      if (tid == 0) { tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid(); }
      if (smem[5] == 0x7f && smem[NST * 16384 - 3] == 0x13) sink[0] = 1;
      return;
    }
  } else {
    // 32 lanes = 512 B of one row (4 stages x 128 B); rows of a warp: w, w + nwarps, ...
    const int lane = tid & 31, w = tid >> 5, nw = nth >> 5;
    for (int s4 = 0; s4 < NST / 4; s4++)
      for (int r = w; r < 128; r += nw) {
        const int s = s4 * 4 + (lane >> 3), c = lane & 7;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s2u(smem + s * 16384 + r * 128 + c * 16)), "l"(base + (size_t)r * RS + s * 128 + c * 16) : "memory");
      }
  }
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[NST * 16384 - 3] == 0x13) sink[0] = 1;
  }
}

// (2e) both ingress paths at once: thread 0 issues TA bytes of region A (shared by SHA CTAs; MC: cluster pairs share it
// and each issues half, multicast) as 16 KB TMA bulk copies into smem [0, TA); all threads cp.async CB bytes of region
// B (shared by SHB CTAs) into smem [TA, TA + CB). TA or CB may be 0.
__global__ void __launch_bounds__(256, 1) mix(const unsigned char* __restrict__ srcA, const unsigned char* __restrict__ srcB, int TA, int SHA,
                                              int MC, int CB, int SHB, unsigned long long* tl, int* sink) {
  extern __shared__ __align__(1024) unsigned char smem[];
  uint64_t* bar = (uint64_t*)(smem + TA + CB);
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  const unsigned char* a = srcA + (long long)(blockIdx.x / SHA) * TA;
  const unsigned char* b = srcB + (long long)(blockIdx.x / SHB) * CB;
  if (tid == 0) {
    mbar_init(s2u(bar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  // cp.async part first (local, no cluster dependence)
  for (int i = tid * 16; i < CB; i += 256 * 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s2u(smem + TA + i)), "l"(b + i) : "memory");
  asm volatile("cp.async.commit_group;" ::: "memory");
  if (MC) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  }
  if (tid == 0 && TA > 0) {
    mbar_expect_tx(s2u(bar), (uint32_t)TA);
    uint32_t rank = 0;
    if (MC) asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
    for (int i = 0; i < TA / 16384; i++) {
      const uint32_t dst = s2u(smem + (size_t)i * 16384);
      if (!MC) {
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     :: "r"(dst), "l"(a + (size_t)i * 16384), "r"(16384), "r"(s2u(bar)) : "memory");
      } else if ((i & 1) == (int)rank) {
        const uint16_t mask = 3;
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                     :: "r"(dst), "l"(a + (size_t)i * 16384), "r"(16384), "r"(s2u(bar)), "h"(mask) : "memory");
      }
    }
  }
  if (tid == 0 && TA == 0) mbar_arrive(s2u(bar));
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  mbar_wait(s2u(bar), 0);
  __syncthreads();
  const uint64_t t2 = gtime();
  if (tid == 0) {
    tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t0; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid();
    if (smem[5] == 0x7f && smem[TA + CB - 3] == 0x13) sink[0] = 1;
  }
  if (MC) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
  }
}

// (3) red.add tails: every CTA adds P floats (v4 / v2 / v1 ops, or plain v4 stores with MODE 3) into tile (cta / S) of out;
// 256 threads, consecutive threads on consecutive 16 B. DELAY: spin that many ns first (models the main loop).
__global__ void __launch_bounds__(256, 1) red(float* __restrict__ out, int P, int S, int MODE, int DELAY, unsigned long long* tl) {
  const int tid = threadIdx.x;
  const uint64_t t0 = gtime();
  if (DELAY) { while (gtime() - t0 < (uint64_t)DELAY) { } }
  const uint64_t t1 = gtime();
  float* base = out + (size_t)(blockIdx.x / S) * P;
  const float v = 1.0f + (blockIdx.x % S);
  if (MODE == 0) {
    for (int i = tid * 4; i < P; i += 256 * 4)
      asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(base + i), "f"(v), "f"(v), "f"(v), "f"(v) : "memory");
  } else if (MODE == 1) {
    for (int i = tid * 2; i < P; i += 256 * 2)
      asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(base + i), "f"(v), "f"(v) : "memory");
  } else if (MODE == 2) {
    for (int i = tid; i < P; i += 256) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(base + i), "f"(v) : "memory");
  } else {
    float* b2 = out + (size_t)blockIdx.x * P;   // distinct regions, plain stores
    for (int i = tid * 4; i < P; i += 256 * 4) *(float4*)(b2 + i) = make_float4(v, v, v, v);
  }
  const uint64_t t2 = gtime();
  if (tid == 0) { tl[blockIdx.x * 4 + 0] = t0; tl[blockIdx.x * 4 + 1] = t1; tl[blockIdx.x * 4 + 2] = t2; tl[blockIdx.x * 4 + 3] = smid(); }
}
}  // namespace mb

void cpa_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(mb::cpa, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 1024); set = true; }
  const int nth = (int)(NTH & 1023), cla = (int)(NTH >> 10);   // NTH bit 10+: launch with a cluster attribute of that size
  if (!cla) {
    mb::cpa<<<(int)G, nth, (int)bytes, st>>>((const unsigned char*)src.data_ptr(), (long long)region, (int)bytes, (int)SH,
                                            (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
    return;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(nth); lc.dynamicSmemBytes = (int)bytes; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cla; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&lc, mb::cpa, (const unsigned char*)src.data_ptr(), (long long)region, (int)bytes, (int)SH,
                                     (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
  TORCH_CHECK(e == cudaSuccess, "cpa launch: ", cudaGetErrorString(e));
}

void ing_run(torch::Tensor src, int64_t G, int64_t region, int64_t NCH, int64_t CH, int64_t SH, int64_t MC, torch::Tensor tl, torch::Tensor sink, int64_t NI) {
  auto st = at::cuda::getCurrentCUDAStream();
  const int smem = (int)(NCH * CH) + 1024;
  static int set = 0;
  if (smem > set) { cudaFuncSetAttribute(mb::ing, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 1024); set = smem; }
  if (MC < 0) {   // plain launch (no cluster attribute)
    mb::ing<<<(int)G, 128, smem, st>>>((const unsigned char*)src.data_ptr(), (long long)region, (int)NCH, (int)CH,
                                       (int)SH, 0, (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr(), (int)NI);
    return;
  }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(128); lc.dynamicSmemBytes = smem; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = MC ? 2 : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&lc, mb::ing, (const unsigned char*)src.data_ptr(), (long long)region, (int)NCH, (int)CH,
                                     (int)SH, (int)MC, (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr(), (int)NI);
  TORCH_CHECK(e == cudaSuccess, "ing launch: ", cudaGetErrorString(e));
}

void ldg_run(torch::Tensor src, int64_t G, int64_t region, int64_t NL, int64_t SH, torch::Tensor tl, torch::Tensor sink, int64_t NTH) {
  auto st = at::cuda::getCurrentCUDAStream();
#define LDGL(nl) if (NL == nl) { mb::ldg<nl><<<(int)G, (int)NTH, 0, st>>>((const uint4*)src.data_ptr(), region / 16, (int)SH, (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr()); return; }
  LDGL(4) LDGL(8) LDGL(16) LDGL(32) LDGL(64)
  TORCH_CHECK(false, "ldg: NL");
}

void cpv_run(torch::Tensor src, int64_t G, int64_t region, int64_t bytes, int64_t RS, int64_t SH, int64_t MODE, torch::Tensor tl, torch::Tensor sink, int64_t NTH) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(mb::cpv, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 2048); set = true; }
  mb::cpv<<<(int)G, (int)NTH, (int)bytes + 256, st>>>((const unsigned char*)src.data_ptr(), (long long)region, (int)bytes, (int)RS, (int)SH, (int)MODE,
                                                (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
}

void xpat_run(torch::Tensor src, int64_t G, int64_t region, int64_t NST, int64_t RS, int64_t SH, int64_t MODE, torch::Tensor tl, torch::Tensor sink, int64_t NTH) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(mb::xpat, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 2048); set = true; }
  mb::xpat<<<(int)G, (int)NTH, (int)NST * 16384 + 256, st>>>((const unsigned char*)src.data_ptr(), (long long)region, (int)NST, (int)RS, (int)SH, (int)MODE,
                                                       (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
}

void mix_run(torch::Tensor srcA, torch::Tensor srcB, int64_t G, int64_t TA, int64_t SHA, int64_t MC, int64_t CB, int64_t SHB, torch::Tensor tl, torch::Tensor sink) {
  auto st = at::cuda::getCurrentCUDAStream();
  static bool set = false;
  if (!set) { cudaFuncSetAttribute(mb::mix, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 2048); set = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)G); lc.blockDim = dim3(256); lc.dynamicSmemBytes = (int)(TA + CB) + 64; lc.stream = st;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = MC ? 2 : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&lc, mb::mix, (const unsigned char*)srcA.data_ptr(), (const unsigned char*)srcB.data_ptr(), (int)TA, (int)SHA,
                                     (int)MC, (int)CB, (int)SHB, (unsigned long long*)tl.data_ptr(), (int*)sink.data_ptr());
  TORCH_CHECK(e == cudaSuccess, "mix launch: ", cudaGetErrorString(e));
}

void red_run(torch::Tensor out, int64_t G, int64_t P, int64_t S, int64_t MODE, int64_t DELAY, torch::Tensor tl) {
  auto st = at::cuda::getCurrentCUDAStream();
  mb::red<<<(int)G, 256, 0, st>>>(out.data_ptr<float>(), (int)P, (int)S, (int)MODE, (int)DELAY, (unsigned long long*)tl.data_ptr());
}
