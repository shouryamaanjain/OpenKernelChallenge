"""Co-residency probe: can one SM run the A-unit loop (decode + mma.sync, B in registers) on warpgroup 0 and the W-unit
stage loop (decode + RS wgmma N, per-stage drain) on warpgroup 1 at the same time with more combined throughput than
either alone? Static shared-memory data (no TMA / barriers): pure issue / tensor / smem throughput. All 132 SMs.
MODE 0: A loop only (warpgroup 0), 1: W loop only (warpgroup 1), 2: both. Also 'A8': the A loop on 8 warps, 'W8': the
W loop on both warpgroups (the kernel's current layouts).
usage: python bench/awconc.py"""
import os, fcntl, statistics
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

// MODE 0: A loop on warps 0-3; 1: W loop on warps 4-7; 2: both; 3: A loop on warps 0-7; 4: W loop on warps 0-7 (two WGs)
template <int NV, int MODE>
__global__ void __launch_bounds__(256, 1) conc(const uint4* src, float* out, long long* cyc, int a_it, int w_it) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int WST = WMT * GRAN + NV * 256;
  unsigned char* astage = sm;                  // 2 x 36 KB
  unsigned char* wstage = sm + 2 * STAGE;      // 2 x (18 KB + token tile), 1 KB aligned
  constexpr int WSTA = (WST + 1023) / 1024 * 1024;
  for (int i = tid; i < (2 * STAGE + 2 * WSTA) / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = src[i];
  // scale bytes: small positive values so that nothing overflows (timing only)
  for (int i = tid; i < 2 * 32; i += blockDim.x) {
    unsigned char* g = astage + (i >> 5) * STAGE + (i & 31) * GRAN + 1024;
    for (int b = 0; b < 128; b++) g[b] = 0x40;
  }
  for (int i = tid; i < 2 * WMT; i += blockDim.x) {
    unsigned char* g = wstage + (i / WMT) * WSTA + (i % WMT) * GRAN + 1024;
    for (int b = 0; b < 128; b++) g[b] = 0x40;
  }
  __syncthreads();
  const bool doA = (MODE == 0 || MODE == 2) ? warp < 4 : MODE == 3;
  const bool doW = (MODE == 1 || MODE == 2) ? warp >= 4 : MODE == 4;
  long long t0 = clock64(), t1 = t0;
  float res = 0.f;
  if (doA) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(0x3f803f80u, 0x3f803f80u + lane, 0x3f803f80u, 0x3f803f80u); bq[j][1] = bq[j][0]; }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    t0 = clock64();
#pragma unroll 1
    for (int it = 0; it < a_it; it++) stage_mma(astage + (it & 1) * STAGE, warp & 7, lane, bq, acc);
    t1 = clock64();
    res = acc[0] + acc[1] + acc[2] + acc[3];
  } else if (doW) {
    float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
    for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
    const int wi = warp & 3, wg = (warp >> 2) & 1;
    t0 = clock64();
#pragma unroll 1
    for (int it = 0; it < w_it; it++) {
      const unsigned char* st = wstage + (it & 1) * WSTA + (MODE == 4 ? wg * 8 * GRAN : 0);
      w_stage<NV>(st, smem_u32(wstage + (it & 1) * WSTA), wi, lane, acc0, acc1);
    }
    t1 = clock64();
#pragma unroll
    for (int i = 0; i < NV / 2; i++) res += acc0[i] + acc1[i];
  }
  out[blockIdx.x * blockDim.x + tid] = res;
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = (doA || doW) ? t1 - t0 : 0;
}

template <int NV, int MODE> void L(const uint4* s, float* o, long long* c, int a_it, int w_it) {
  constexpr int WST = WMT * GRAN + NV * 256, WSTA = (WST + 1023) / 1024 * 1024;
  const int smem = 2 * STAGE + 2 * WSTA;
  cudaFuncSetAttribute(conc<NV, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  conc<NV, MODE><<<132, 256, smem>>>(s, o, c, a_it, w_it);
}
torch::Tensor run(torch::Tensor src, int64_t nv, int64_t mode, int64_t a_it, int64_t w_it) {
  auto o = torch::zeros({132 * 256}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto c = torch::zeros({132 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint4* s = (const uint4*)src.data_ptr(); float* op = (float*)o.data_ptr(); long long* cp = (long long*)c.data_ptr();
#define DISPATCH(N) \
  if (nv == N) { if (mode == 0) L<N, 0>(s, op, cp, a_it, w_it); if (mode == 1) L<N, 1>(s, op, cp, a_it, w_it); \
                 if (mode == 2) L<N, 2>(s, op, cp, a_it, w_it); if (mode == 3) L<N, 3>(s, op, cp, a_it, w_it); \
                 if (mode == 4) L<N, 4>(s, op, cp, a_it, w_it); }
  DISPATCH(32) DISPATCH(48) DISPATCH(64)
  return c;
}
'''
m = load_inline('awconc1', 'torch::Tensor run(torch::Tensor src, int64_t nv, int64_t mode, int64_t a_it, int64_t w_it);',
                cuda_sources=[CU], functions=['run'], verbose=False,
                extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'])
src = torch.randint(0, 2**31 - 1, (2 * 36864 + 2 * 36864,), dtype=torch.int64, device='cuda').to(torch.int32)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)


def meas(nv, mode, a_it, w_it):
    vals = []
    for _ in range(3):
        c = m.run(src, nv, mode, a_it, w_it); torch.cuda.synchronize()
        vals.append(c.view(132, 8).double())
    c = sorted(vals, key=lambda v: v.sum().item())[1]
    a = c[:, 0:4].max(1).values.median().item() if mode in (0, 2) else c.max(1).values.median().item() if mode == 3 else 0
    w = c[:, 4:8].max(1).values.median().item() if mode in (1, 2) else c.max(1).values.median().item() if mode == 4 else 0
    return a, w


# A: per stage_mma call a warp decodes 32 words (4 granules x 2 x 4); 4 warps = half a 36 KB unit
# W: per w_stage a warpgroup does 8 m-tiles x 1 granule = 9 KB (= one WG's half of an 18 KB W stage)
for nv in (32, 48, 64):
    A_IT, W_IT = 2000, 1000
    ta, _ = meas(nv, 0, A_IT, W_IT)
    _, tw = meas(nv, 1, A_IT, W_IT)
    # choose iteration counts so that A alone ~= W alone in time, then run both
    w_it = max(50, int(W_IT * ta / tw))
    _, tw2 = meas(nv, 1, A_IT, w_it)
    ta_c, tw_c = meas(nv, 2, A_IT, w_it)
    ta8, _ = meas(nv, 3, A_IT, W_IT)
    _, tw8 = meas(nv, 4, A_IT, W_IT)
    a_rate = A_IT / ta          # A calls per cycle (4 warps), alone
    w_rate = w_it / tw2         # W WG-stages per cycle, alone
    a_c, w_c = A_IT / ta_c, w_it / tw_c
    ra8, rw8 = 2 * A_IT / ta8, 2 * W_IT / tw8   # 4-warp A calls / WG-stages per cycle with the SM's 8 warps on one kind
    print(f"N{nv}: alone: A(4w) {ta / A_IT:6.0f} cyc/call, W(1WG) {tw2 / w_it:6.0f} cyc/WG-stage | 8 warps: A {ta8 / A_IT / 2:6.0f} "
          f"cyc per 4-warp call, W {tw8 / W_IT / 2:6.0f} cyc per WG-stage | together: A {ta_c / A_IT:6.0f} ({a_c / a_rate * 100:3.0f}% of "
          f"alone), W {tw_c / w_it:6.0f} ({w_c / w_rate * 100:3.0f}%) | co-resident work rate vs time-sharing the SM between "
          f"8-warp A and 8-warp W: {a_c / ra8 + w_c / rw8:4.2f}x", flush=True)
