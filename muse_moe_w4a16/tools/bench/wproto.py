"""W-stage protocol cost (static shared-memory stages, no TMA): 8 consumer warps (two warpgroups, the kernel's W stage:
decode + RS wgmma N, per-stage drain) + a producer thread with the kernel's full / empty ring barriers.
  0: no barriers (static loop, drain)            1: barriers + drain + empty arrive (the kernel's protocol)
  2: barriers, no per-stage drain (slot s released after stage s+1's first group is committed and waited to <=1)
  3: no barriers, no drain                       4: barriers, each warpgroup on its own slots (PSLOT-like)
usage: python bench/wproto.py"""
import os, fcntl
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline
CU = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int GRAN = 1152, STAGE = 32 * GRAN, WMT = 16;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
template <int N> __device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc); }
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32); }

// the kernel's A loop: one warp, granules 4 w .. 4 w + 3 of a 36 KB stage (8 k-steps x 4 words per granule pair)
__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2], float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * 4 * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < 4; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}

// the kernel's W stage (one warpgroup's 8 m-tiles: warp wi owns m-tiles wi and wi + 4), decode + RS wgmma, drain
template <int NV>
__device__ __forceinline__ void w_stage(const unsigned char* st, uint32_t st_s, int wi, int lane, float* acc0, float* acc1) {
  const uint64_t d0 = bdesc(st_s + WMT * GRAN);
  const unsigned char* ga = st + wi * GRAN;
  const unsigned char* gb = st + (wi + 4) * GRAN;
  const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
  const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
  uint4 qa[2], qb[2];
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
    qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
  }
  constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
    const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
    for (int s0 = 0; s0 < 4; s0 += GS) {
      uint32_t A[GS][8];
#pragma unroll
      for (int u = 0; u < GS; u++) {
        dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
        dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
      }
      wg_fence();
#pragma unroll
      for (int u = 0; u < GS; u++) {
        const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
        wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
        wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
      }
      wg_commit();
      wg_wait<1>();
    }
  }
  wg_wait<0>();
}


constexpr int NSLOT = 4;
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok; }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_arrive_relaxed(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }

// one warpgroup's half of a W stage, without the final drain (the caller drains or not)
template <int NV>
__device__ __forceinline__ void w_stage_nd(const unsigned char* st, uint32_t st_s, int wi, int lane, float* acc0, float* acc1) {
  const uint64_t d0 = bdesc(st_s + WMT * GRAN);
  const unsigned char* ga = st + wi * GRAN;
  const unsigned char* gb = st + (wi + 4) * GRAN;
  const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
  const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
  uint4 qa[2], qb[2];
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
    qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
  }
  constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
    const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
    for (int s0 = 0; s0 < 4; s0 += GS) {
      uint32_t A[GS][8];
#pragma unroll
      for (int u = 0; u < GS; u++) {
        dequant(sel4(qa[jj], s0 + u), Sga, Sha, A[u][0], A[u][1], A[u][2], A[u][3]);
        dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
      }
      wg_fence();
#pragma unroll
      for (int u = 0; u < GS; u++) {
        const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
        wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
        wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
      }
      wg_commit();
      wg_wait<1>();
    }
  }
}

template <int NV, int MODE>
__global__ void __launch_bounds__(288, 1) wp(const uint4* src, float* out, long long* cyc, int stages) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int WST = WMT * GRAN + NV * 256, WSTA = (WST + 1023) / 1024 * 1024;
  const uint32_t ring_s = smem_u32(sm), bars = ring_s + NSLOT * WSTA;
  for (int i = tid; i < NSLOT * WSTA / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = src[i % 4096];
  for (int i = tid; i < NSLOT * WMT; i += blockDim.x) {
    unsigned char* g = sm + (i / WMT) * WSTA + (i % WMT) * GRAN + 1024;
    for (int b = 0; b < 128; b++) g[b] = 0x40;
  }
  if (tid == 0) {
    for (int s = 0; s < 2 * NSLOT; s++) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (2 * NSLOT + s), MODE == 4 ? 4 : 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long t0 = clock64();
  float res = 0.f;
  if (warp < 8) {
    const int wi = warp & 3, wg = warp >> 2;
    float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
    for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
    // MODE 4: warpgroup wg uses barrier set wg (full bars + 8 (wg NSLOT + s), empty count 4)
    const uint32_t fb = bars + (MODE == 4 ? 8 * wg * NSLOT : 0), eb = bars + 8 * 2 * NSLOT + (MODE == 4 ? 8 * wg * NSLOT : 0);
#pragma unroll 1
    for (int n = 0; n < stages; n++) {
      const int slot = n % NSLOT;
      if (MODE == 1 || MODE == 2 || MODE == 4) mbar_wait(fb + 8 * slot, (n / NSLOT) & 1);
      w_stage_nd<NV>(sm + slot * WSTA + wg * 8 * GRAN, ring_s + slot * WSTA, wi, lane, acc0, acc1);
      if (MODE == 0 || MODE == 1 || MODE == 4) wg_wait<0>();
      if (MODE == 1 || MODE == 4) { __syncwarp(); if (lane == 0) mbar_arrive_relaxed(eb + 8 * slot); }
      if (MODE == 2 && n > 0) { __syncwarp(); if (lane == 0) mbar_arrive_relaxed(eb + 8 * ((n - 1) % NSLOT)); }
    }
    wg_wait<0>();
    if (MODE == 2) { __syncwarp(); if (lane == 0) mbar_arrive_relaxed(eb + 8 * ((stages - 1) % NSLOT)); }
#pragma unroll
    for (int i = 0; i < NV / 2; i++) res += acc0[i] + acc1[i];
  } else if (lane < (MODE == 4 ? 2 : 1) && (MODE == 1 || MODE == 2 || MODE == 4)) {  // producer(s)
    const uint32_t fb = bars + 8 * lane * NSLOT, eb = bars + 8 * 2 * NSLOT + 8 * lane * NSLOT;
#pragma unroll 1
    for (int n = 0; n < stages; n++) {
      const int slot = n % NSLOT;
      mbar_wait(eb + 8 * slot, ((n / NSLOT) & 1) ^ 1);
      mbar_arrive(fb + 8 * slot);
    }
  }
  const long long t1 = clock64();
  out[blockIdx.x * blockDim.x + tid] = res;
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
}
template <int NV, int MODE> void L(const uint4* s, float* o, long long* c, int stages) {
  constexpr int WST = WMT * GRAN + NV * 256, WSTA = (WST + 1023) / 1024 * 1024;
  const int smem = NSLOT * WSTA + 512;
  cudaFuncSetAttribute(wp<NV, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  wp<NV, MODE><<<132, 288, smem>>>(s, o, c, stages);
}
torch::Tensor run(torch::Tensor src, int64_t nv, int64_t mode, int64_t stages) {
  auto o = torch::zeros({132 * 288}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto c = torch::zeros({132}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint4* s = (const uint4*)src.data_ptr(); float* op = (float*)o.data_ptr(); long long* cp = (long long*)c.data_ptr();
#define D(N) if (nv == N) { if (mode == 0) L<N, 0>(s, op, cp, stages); if (mode == 1) L<N, 1>(s, op, cp, stages); \
  if (mode == 2) L<N, 2>(s, op, cp, stages); if (mode == 3) L<N, 3>(s, op, cp, stages); if (mode == 4) L<N, 4>(s, op, cp, stages); }
  D(32) D(48) D(64)
  return c;
}
'''
m = load_inline('wproto1', 'torch::Tensor run(torch::Tensor src, int64_t nv, int64_t mode, int64_t stages);', cuda_sources=[CU],
                functions=['run'], verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'])
src = torch.randint(0, 2**31 - 1, (4096 * 4,), dtype=torch.int64, device='cuda').to(torch.int32)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
S = 1500
names = {0: 'static + drain', 1: 'barriers + drain (kernel)', 2: 'barriers, pipelined release', 3: 'static, no drain', 4: 'per-WG slots + drain'}
for nv in (32, 48, 64):
    for mode in (0, 1, 2, 3, 4):
        vals = []
        for _ in range(5):
            c = m.run(src, nv, mode, S); torch.cuda.synchronize()
            vals.append(c.double().median().item() / S)
        print(f"N{nv} mode {mode} ({names[mode]:28s}): {sorted(vals)[2]:6.0f} cycles per 18 KB stage", flush=True)
