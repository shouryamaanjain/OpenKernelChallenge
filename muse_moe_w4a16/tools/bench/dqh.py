"""Decode / tensor overlap microbenchmark (8 consumer warps, one m-tile each, granules from shared memory).
Modes: 0 decode + wgmma RS (W path), 1 decode only, 2 wgmma only (fixed A), 3 decode + mma.sync (A path).
Reports cycles per 36 KB-equivalent (one m-tile x full K per warp-slot... i.e. 32 granules per SM / 8 warps)."""
import os, sys, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline


def wgmma_fn(N):
    nacc = N // 2
    dl = ",".join(f"%{i}" for i in range(nacc))
    a0 = nacc
    return f'''
__device__ __forceinline__ void wgmma_n{N}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
  asm volatile("{{\\n"
    "wgmma.mma_async.sync.aligned.m64n{N}k16.f32.bf16.bf16 {{{dl}}}, {{%{a0},%{a0+1},%{a0+2},%{a0+3}}}, %{a0+4}, 1, 1, 1, 0;\\n"
    "}}\\n"
    : {", ".join(f'"+f"(d[{i}])' for i in range(nacc))}
    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}}
'''

CU = r'''
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
#if DQV == 0
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2((q << 3) & 0x81C081C0u, Sh);
  a2 = hmul2((q << 6) & 0x81C081C0u, Sg);
  a3 = hmul2(((q >> 3) & 0x01800180u) | ((q >> 7) & 0x00400040u) | ((q << 1) & 0x80008000u), Sh);
#else
  // cost probe: 4 masks + 3 shifts (no 4th-output shuffle): what a perfect layout would cost
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2((q << 3) & 0x81C081C0u, Sh);
  a2 = hmul2((q << 6) & 0x81C081C0u, Sg);
  a3 = hmul2((q >> 3) & 0x81C081C0u, Sh);
#endif
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
''' + "".join(wgmma_fn(n) for n in (16, 32, 64)) + r'''
template <int N> __device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc);
}
constexpr int GR = 1152;
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
template <int MODE, int N, int GS, int WT>
__global__ void __launch_bounds__(256, 1) bench(const unsigned char* gsrc, int iters, float* out, long long* cyc) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int bytes = 8 * GR + N * 256 + 64;
  for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(gsrc)[i % 576];
  volatile int* zero = reinterpret_cast<volatile int*>(sm + bytes);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  float acc[N / 2];
#pragma unroll
  for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
  float macc[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t x = 0;
  const uint32_t st_s = (uint32_t)__cvta_generic_to_shared(sm);
  uint32_t A0[4][4];
  if (MODE == 2) {
#pragma unroll
    for (int u = 0; u < 4; u++)
#pragma unroll
      for (int r = 0; r < 4; r++) A0[u][r] = 0x3f803f80u ^ (lane * 7 + u * 3 + r);
  }
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    const int off = *zero;
    const unsigned char* ga = sm + off + warp * GR;
    const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint64_t d0 = bdesc(st_s + off + 8 * GR);
    uint4 qa[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++) qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += GS) {
      uint32_t A[GS][4];
#pragma unroll
      for (int u = 0; u < GS; u++) {
        const int k = k0 + u, jj = k >> 2, s = k & 3;
        if (MODE == 2) {
#pragma unroll
          for (int r = 0; r < 4; r++) A[u][r] = A0[u & 3][r];
        } else {
          const uint32_t Sg = scale2(sa, 2 * jj), Sh = scale2(sa, 2 * jj + 1);
          dequant(sel4(qa[jj], s), Sg, Sh, A[u][0], A[u][1], A[u][2], A[u][3]);
        }
      }
      if (MODE == 1) {
#pragma unroll
        for (int u = 0; u < GS; u++) x ^= A[u][0] ^ A[u][1] ^ A[u][2] ^ A[u][3];
      } else if (MODE == 3) {
#pragma unroll
        for (int u = 0; u < GS; u++) mma16816(macc, A[u][0], A[u][1], A[u][2], A[u][3], qa[0].x ^ u, qa[1].y ^ u);
      } else {
        wg_fence();
#pragma unroll
        for (int u = 0; u < GS; u++) {
          const uint64_t desc = d0 + (uint64_t)((((k0 + u) * (N / 8) * 256) >> 4));
          wgmma<N>(acc, A[u][0], A[u][1], A[u][2], A[u][3], desc);
        }
        wg_commit();
        wg_wait<WT>();
      }
    }
  }
  if (MODE == 0 || MODE == 2) wg_wait<0>();
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  float s = macc[0] + macc[1] + macc[2] + macc[3] + (float)x;
#pragma unroll
  for (int i = 0; i < N / 2; i++) s += acc[i];
  out[blockIdx.x * 256 + threadIdx.x] = s;
}

// HMMA W path: each warp 4 m-tiles (rows 64), per k-step: B fragments for all N via ldmatrix from the core-matrix tile,
// 4 dequants (one per m-tile), N/8 HMMA per m-tile.
template <int N>
__global__ void __launch_bounds__(256, 1) benchh(const unsigned char* gsrc, int iters, float* out, long long* cyc) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int bytes = 32 * GR + N * 256 + 64;   // 32 granules (8 warps x 4 m-tiles) + B for one 128-K stage
  for (int i = threadIdx.x; i < bytes / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(gsrc)[i % 576];
  volatile int* zero = reinterpret_cast<volatile int*>(sm + bytes);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  float acc[4][N / 8][4];
#pragma unroll
  for (int m = 0; m < 4; m++)
#pragma unroll
    for (int j = 0; j < N / 8; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) acc[m][j][q] = 0.f;
  const uint32_t st_s = (uint32_t)__cvta_generic_to_shared(sm);
  const long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    const int off = *zero;
    // one granule (128 K = 8 k-steps) of 4 m-tiles per warp
    uint32_t sa[4]; uint4 qa[4][2];
#pragma unroll
    for (int m = 0; m < 4; m++) {
      const unsigned char* ga = sm + off + (warp * 4 + m) * GR;
      sa[m] = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      qa[m][0] = *reinterpret_cast<const uint4*>(ga + lane * 16);
      qa[m][1] = *reinterpret_cast<const uint4*>(ga + 512 + lane * 16);
    }
    const uint32_t bbase = st_s + off + 32 * GR;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      const int jj = k >> 2, s = k & 3;
      // B: k-step k, n-groups 0..N/8-1: core matrices at [k][ng][h][8 rows][16 B]
      uint32_t b[N / 8][2];
#pragma unroll
      for (int ng = 0; ng < N / 8; ng += 2) {
        const uint32_t addr = bbase + ((k * (N / 8) + ng) * 2) * 128 + (lane & 7) * 16 + (lane >> 3) * 128;
        uint32_t r0, r1, r2, r3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
        b[ng][0] = r0; b[ng][1] = r1; b[ng + 1][0] = r2; b[ng + 1][1] = r3;
      }
#pragma unroll
      for (int m = 0; m < 4; m++) {
        const uint32_t Sg = scale2(sa[m], 2 * jj), Sh = scale2(sa[m], 2 * jj + 1);
        uint32_t a0, a1, a2, a3;
        dequant(sel4(qa[m][jj], s), Sg, Sh, a0, a1, a2, a3);
#pragma unroll
        for (int j = 0; j < N / 8; j++) mma16816(acc[m][j], a0, a1, a2, a3, b[j][0], b[j][1]);
      }
    }
  }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  float sum = 0.f;
#pragma unroll
  for (int m = 0; m < 4; m++)
#pragma unroll
    for (int j = 0; j < N / 8; j++)
#pragma unroll
      for (int q = 0; q < 4; q++) sum += acc[m][j][q];
  out[blockIdx.x * 256 + threadIdx.x] = sum;
}
template <int N> void launchh(const unsigned char* s, int iters, float* out, long long* cyc) {
  const int smem = 32 * GR + N * 256 + 128;
  cudaFuncSetAttribute(benchh<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  benchh<N><<<132, 256, smem>>>(s, iters, out, cyc);
}
template <int MODE, int N, int GS, int WT> void launch(const unsigned char* s, int iters, float* out, long long* cyc) {
  const int smem = 8 * GR + N * 256 + 128;
  cudaFuncSetAttribute(bench<MODE, N, GS, WT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bench<MODE, N, GS, WT><<<132, 256, smem>>>(s, iters, out, cyc);
}
void run(torch::Tensor src, int64_t mode, int64_t N, int64_t gs, int64_t wt, int64_t iters, torch::Tensor out, torch::Tensor cyc) {
  auto s = (const unsigned char*)src.data_ptr(); float* o = out.data_ptr<float>(); long long* c = (long long*)cyc.data_ptr();
#define L(M, NN, G, W) if (mode == M && N == NN && gs == G && wt == W) launch<M, NN, G, W>(s, iters, o, c);
  L(0, 16, 4, 1) L(0, 32, 4, 1) L(0, 64, 4, 1) L(0, 32, 2, 1) L(0, 32, 8, 1) L(0, 32, 4, 2) L(0, 32, 4, 0)
  if (mode == 5 && N == 16) launchh<16>(s, iters, o, c);
  if (mode == 5 && N == 32) launchh<32>(s, iters, o, c);
  if (mode == 5 && N == 64) launchh<64>(s, iters, o, c);
  L(1, 32, 4, 1) L(2, 16, 4, 1) L(2, 32, 4, 1) L(2, 64, 4, 1) L(3, 32, 4, 1)
}
'''
dqv = int(os.environ.get('DQV', '0'))
m = load_inline(f'dq_bench_h{dqv}', cpp_sources='void run(torch::Tensor src, int64_t mode, int64_t N, int64_t gs, int64_t wt, int64_t iters, torch::Tensor out, torch::Tensor cyc);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math', f'-DDQV={dqv}'], verbose=False)
src = torch.randint(0, 255, (576 * 16,), dtype=torch.uint8, device='cuda')
src[::2] &= 0x77  # keep values finite-ish
out = torch.zeros(132 * 256, device='cuda'); cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda')
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for mode, N, gs, wt, name in [(1, 32, 4, 1, 'decode only'), (3, 32, 4, 1, 'decode+mma.sync N8 (A path)'), (0, 16, 4, 1, 'wgmma RS N16'), (5, 16, 4, 1, 'HMMA W N16'), (0, 32, 4, 1, 'wgmma RS N32'), (5, 32, 4, 1, 'HMMA W N32'), (0, 64, 4, 1, 'wgmma RS N64'), (5, 64, 4, 1, 'HMMA W N64')]:
    m.run(src, mode, N, gs, wt, 10, out, cyc); torch.cuda.synchronize()
    m.run(src, mode, N, gs, wt, 2000, out, cyc); torch.cuda.synchronize()
    cy = cyc.float().mean().item() / 2000 / (4 if mode == 5 else 1)
    # one iteration = 1 granule per warp = 8 granules per SM; 36 KB = 32 granules
    print(f'DQV{dqv} {name:28s}: {cy:7.1f} cycles/granule-iter -> {4 * cy:7.1f} per 36 KB-equivalent', flush=True)
