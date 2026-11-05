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


__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
// MODE 0: stage_mma only on static slots. MODE 4: + one lane streams 36 KB TMA chunks (2 in flight) from gsrc
// (gbytes, wrapping) into a 2 x 36 KB scratch area nobody reads, until the consumers finish.
template <int MODE>
__global__ void __launch_bounds__(384, 1) atma(const uint4* src, const unsigned char* gsrc, long long gbytes, float* out,
                                               long long* cyc, long long* nchunk, int units) {
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  constexpr int NS = 2;
  unsigned char* ring = sm;
  unsigned char* scr = sm + NS * STAGE;
  const uint32_t bars = smem_u32(sm + 2 * NS * STAGE);
  volatile int* stop = reinterpret_cast<volatile int*>(sm + 2 * NS * STAGE + 64);
  for (int i = tid; i < NS * STAGE / 16; i += blockDim.x) reinterpret_cast<uint4*>(ring)[i] = src[i % (2 * STAGE / 16)];
  for (int i = tid; i < NS * 32; i += blockDim.x) {
    unsigned char* g = ring + (i >> 5) * STAGE + (i & 31) * GRAN + 1024;
    for (int b = 0; b < 128; b++) g[b] = 0x40;
  }
  if (tid == 0) {
    for (int s = 0; s < 2; s++) mbar_init(bars + 8 * s, 1);
    *stop = 0;
    *reinterpret_cast<volatile int*>(sm + 2 * NS * STAGE + 68) = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long t0 = clock64();
  float res = 0.f;
  if (warp < NCW) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(0x3f803f80u, 0x3f803f80u + lane, 0x3f803f80u, 0x3f803f80u); bq[j][1] = bq[j][0]; }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int n = 0; n < units; n++) stage_mma(ring + (n % NS) * STAGE, warp, lane, bq, acc);
    res = acc[0] + acc[1] + acc[2] + acc[3];
    const long long t1 = clock64();
    if (lane == 0) atomicMax(reinterpret_cast<unsigned long long*>(&cyc[blockIdx.x]), (unsigned long long)(t1 - t0));
    __syncwarp();
    if (lane == 0) atomicAdd(reinterpret_cast<int*>(sm + 2 * NS * STAGE + 68), 1);
  } else if (warp == NCW && MODE == 4 && lane == 0) {
    const long long nch = gbytes / STAGE;
    long long k = (long long)blockIdx.x * 7;
    long long issued = 0;
    // prime 2
    for (int s = 0; s < 2; s++) {
      mbar_expect_tx(bars + 8 * s, STAGE);
      tma_load(smem_u32(scr + s * STAGE), gsrc + (k % nch) * STAGE, STAGE, bars + 8 * s); k++; issued++;
    }
    int ph[2] = {0, 0};
    for (;;) {
      const int s = issued & 1;
      mbar_wait(bars + 8 * s, ph[s]); ph[s] ^= 1;
      if (*reinterpret_cast<volatile int*>(sm + 2 * NS * STAGE + 68) >= NCW) break;
      mbar_expect_tx(bars + 8 * s, STAGE);
      tma_load(smem_u32(scr + s * STAGE), gsrc + (k % nch) * STAGE, STAGE, bars + 8 * s); k++; issued++;
    }
    mbar_wait(bars + 8 * ((issued + 1) & 1), ph[(issued + 1) & 1]);
    nchunk[blockIdx.x] = issued;
  }
  out[blockIdx.x * blockDim.x + tid] = res;
}
template <int MODE> void L(const uint4* s, const unsigned char* g, long long gb, float* o, long long* c, long long* nc, int units, int grid) {
  const int smem = 2 * 2 * STAGE + 256;
  cudaFuncSetAttribute(atma<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  atma<MODE><<<grid, 384, smem>>>(s, g, gb, o, c, nc, units);
}
std::vector<torch::Tensor> run(torch::Tensor src, torch::Tensor gsrc, int64_t mode, int64_t units, int64_t grid) {
  auto o = torch::zeros({grid * 384}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto c = torch::zeros({grid}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  auto nc = torch::zeros({grid}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint4* s = (const uint4*)src.data_ptr(); float* op = (float*)o.data_ptr(); long long* cp = (long long*)c.data_ptr();
  const unsigned char* g = (const unsigned char*)gsrc.data_ptr();
  if (mode == 0) L<0>(s, g, gsrc.numel(), op, cp, (long long*)nc.data_ptr(), units, grid);
  if (mode == 4) L<4>(s, g, gsrc.numel(), op, cp, (long long*)nc.data_ptr(), units, grid);
  return {c, nc};
}
'''
m = load_inline('atma1', 'std::vector<torch::Tensor> run(torch::Tensor src, torch::Tensor gsrc, int64_t mode, int64_t units, int64_t grid);', cuda_sources=[CU],
                functions=['run'], verbose=False, extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math'])
src = torch.randint(0, 2**31 - 1, (2 * 36864 // 4,), dtype=torch.int64, device='cuda').to(torch.int32)
import sys, time
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
U = 2000
gsmall = torch.randint(0, 255, (132 * 2 * 36864,), dtype=torch.uint8, device='cuda')   # ~9.7 MB: L2-resident
gbig = torch.randint(0, 255, (1 << 30,), dtype=torch.uint8, device='cuda')            # 1 GB: DRAM stream
for grid in (132, 80):
    for mode, g, nm in ((0, gsmall, 'stage_mma only'), (4, gsmall, '+TMA from L2 (9.7 MB)'), (4, gbig, '+TMA from DRAM (1 GB)')):
        vals = []; rates = []
        for _ in range(5):
            t = time.perf_counter()
            c, nc = m.run(src, g, mode, U, grid); torch.cuda.synchronize()
            vals.append(c.double().median().item() / U)
            if mode == 4:
                cyc = c.double().median().item()
                rates.append(nc.double().sum().item() * 36864 / (cyc / 1.755e9) / 1e12)
        v = sorted(vals)[2]
        r = (sorted(rates)[2] if rates else 0.0)
        print(f"grid {grid:3d} {nm:24s}: {v:7.0f} cycles per 36 KB unit  TMA {r:5.2f} TB/s (at 1.755 GHz)", flush=True)
