"""A-unit pipeline protocol cost (consumer-bound regime, static shared-memory stages, no TMA): producer thread (full /
empty ring barriers), 8 consumer warps (stage_mma on their 512-K slice, post of the 16x8 partial to one of NPART
buffers, slot release), reducer warp (sums the 8 partials). Compares per-unit cycles of:
  0: stage_mma only (no barriers)                       1: full protocol (the kernel's)
  2: slot barriers only (no post / reducer)             3: protocol, post every 2 units (two m-tiles per buffer)
usage: python bench/aproto.py"""
import os, fcntl
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int GRAN = 1152, STAGE = 32 * GRAN, NSLOT = 4, NPART = 4, NCW = 8;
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
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok; }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) { while (!mbar_try(bar, parity)) {} }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_arrive_relaxed(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_arrive_release(uint32_t bar) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }

template <int MODE>
__global__ void __launch_bounds__(384, 1) aproto(const uint4* src, float* out, long long* cyc, int units) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  unsigned char* ring = sm;
  float4* part = reinterpret_cast<float4*>(sm + NSLOT * STAGE);           // [NPART][2][NCW][32]
  const uint32_t bars = smem_u32(sm + NSLOT * STAGE + NPART * 2 * NCW * 32 * 16);
  // full[s] = bars + 8 s, empty[s] = bars + 8 (NSLOT + s), pfull[b] = bars + 8 (2 NSLOT + b), pempty[b] = ... + NPART
  for (int i = tid; i < NSLOT * STAGE / 16; i += blockDim.x) reinterpret_cast<uint4*>(ring)[i] = src[i % (2 * STAGE / 16)];
  for (int i = tid; i < NSLOT * 32; i += blockDim.x) {
    unsigned char* g = ring + (i >> 5) * STAGE + (i & 31) * GRAN + 1024;
    for (int b = 0; b < 128; b++) g[b] = 0x40;
  }
  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(bars + 8 * s, 1); mbar_init(bars + 8 * (NSLOT + s), NCW); }
    for (int b = 0; b < NPART; b++) { mbar_init(bars + 8 * (2 * NSLOT + b), NCW); mbar_init(bars + 8 * (2 * NSLOT + NPART + b), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long t0 = clock64();
  float res = 0.f;
  if (warp < NCW) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(0x3f803f80u, 0x3f803f80u + lane, 0x3f803f80u, 0x3f803f80u); bq[j][1] = bq[j][0]; }
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, keep[4] = {0.f, 0.f, 0.f, 0.f};
    int na = 0;
#pragma unroll 1
    for (int n = 0; n < units; n++) {
      const int slot = n % NSLOT;
      if (MODE != 0) mbar_wait(bars + 8 * slot, (n / NSLOT) & 1);
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
      if (MODE == 1 || (MODE == 3 && (n & 1))) {
        const int b = na % NPART;
        mbar_wait(bars + 8 * (2 * NSLOT + NPART + b), ((na / NPART) & 1) ^ 1);
        part[((b * 2 + 0) * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        if (MODE == 3) part[((b * 2 + 1) * NCW + warp) * 32 + lane] = make_float4(keep[0], keep[1], keep[2], keep[3]);
        __syncwarp();
        if (lane == 0) mbar_arrive_release(bars + 8 * (2 * NSLOT + b));
        na++;
#pragma unroll
        for (int k = 0; k < 4; k++) acc[k] = 0.f;
      } else if (MODE == 3) {
#pragma unroll
        for (int k = 0; k < 4; k++) { keep[k] = acc[k]; acc[k] = 0.f; }
      }
      if (MODE != 0) { __syncwarp(); if (lane == 0) mbar_arrive_relaxed(bars + 8 * (NSLOT + slot)); }
    }
    res = acc[0] + acc[1] + acc[2] + acc[3] + keep[0];
  } else if (warp == NCW && MODE != 0) {  // producer
    if (lane == 0) {
#pragma unroll 1
      for (int n = 0; n < units; n++) {
        const int slot = n % NSLOT;
        mbar_wait(bars + 8 * (NSLOT + slot), ((n / NSLOT) & 1) ^ 1);
        mbar_arrive(bars + 8 * slot);
      }
    }
  } else if (warp == NCW + 1 && (MODE == 1 || MODE == 3)) {  // reducer
    const int posts = MODE == 1 ? units : units / 2;
    float s = 0.f;
#pragma unroll 1
    for (int k = 0; k < posts; k++) {
      const int b = k % NPART;
      mbar_wait(bars + 8 * (2 * NSLOT + b), (k / NPART) & 1);
#pragma unroll
      for (int h = 0; h < (MODE == 3 ? 2 : 1); h++) {
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int w = 0; w < NCW; w++) {
          const float4 v = part[((b * 2 + h) * NCW + w) * 32 + lane];
          t.x += v.x; t.y += v.y; t.z += v.z; t.w += v.w;
        }
        s += t.x + t.y + t.z + t.w;
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bars + 8 * (2 * NSLOT + NPART + b));
    }
    res = s;
  }
  const long long t1 = clock64();
  out[blockIdx.x * blockDim.x + tid] = res;
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
}
template <int MODE> void L(const uint4* s, float* o, long long* c, int units) {
  const int smem = NSLOT * STAGE + NPART * 2 * NCW * 32 * 16 + 256;
  cudaFuncSetAttribute(aproto<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  aproto<MODE><<<132, 384, smem>>>(s, o, c, units);
}
torch::Tensor run(torch::Tensor src, int64_t mode, int64_t units) {
  auto o = torch::zeros({132 * 384}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto c = torch::zeros({132}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint4* s = (const uint4*)src.data_ptr(); float* op = (float*)o.data_ptr(); long long* cp = (long long*)c.data_ptr();
  if (mode == 0) L<0>(s, op, cp, units);
  if (mode == 1) L<1>(s, op, cp, units);
  if (mode == 2) L<2>(s, op, cp, units);
  if (mode == 3) L<3>(s, op, cp, units);
  return c;
}
'''
m = load_inline('aproto1', 'torch::Tensor run(torch::Tensor src, int64_t mode, int64_t units);', cuda_sources=[CU],
                functions=['run'], verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'])
src = torch.randint(0, 2**31 - 1, (2 * 36864 // 4,), dtype=torch.int64, device='cuda').to(torch.int32)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
U = 2000
names = {0: 'stage_mma only', 1: 'kernel protocol', 2: 'slot barriers only', 3: 'post every 2 units'}
for mode in (0, 1, 2, 3):
    vals = []
    for _ in range(5):
        c = m.run(src, mode, U); torch.cuda.synchronize()
        vals.append(c.double().median().item() / U)
    v = sorted(vals)[2]
    print(f"mode {mode} ({names[mode]:20s}): {v:7.0f} cycles per 36 KB unit ({v / 1.755:6.0f} ns at 1.755 GHz)", flush=True)
