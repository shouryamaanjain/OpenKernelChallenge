"""A-loop IPC probe: the kernel's stage_mma (v30 dequant, 2 accumulators) on shared-resident data, 8 consumer warps
(+4 idle support warps, launch bound 168 regs like the kernel), no unit boundary. For ncu stall/pipe analysis:
  ncu --section WarpStateStats --section ComputeWorkloadAnalysis --section InstructionStats -k regex:bench \
      python3 bench/aipc.py MODE
MODE 0 = stage_mma, 1 = 4 accumulators, 2 = decode only (xor-reduce), 3 = mma only (constant A)."""
import os, sys, fcntl
os.environ['TORCH_CUDA_ARCH_LIST'] = '9.0a'
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
#ifndef DQV
#define DQV 0
#endif
__device__ __forceinline__ uint32_t mlo(uint32_t a, uint32_t b) { uint32_t d; asm("mul.lo.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t mhi(uint32_t a, uint32_t b) { uint32_t d; asm("mul.hi.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
#if DQV == 0
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
#elif DQV == 1
  // rotates on the FMA-heavy pipe: (q << k) by IMAD, (q >> (32 - k)) by IMAD.HI, one LOP3 to merge + mask
  a1 = hmul2((mlo(q, 1u << 10) | mhi(q, 1u << 10)) & 0x81C081C0u, Sh);
  a2 = hmul2((mlo(q, 1u << 13) | mhi(q, 1u << 13)) & 0x81C081C0u, Sg);
#elif DQV == 2
  // only a1's rotate on the FMA pipe
  a1 = hmul2((mlo(q, 1u << 10) | mhi(q, 1u << 10)) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
#endif
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
  return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dequant_p(uint32_t q, uint32_t Sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = bmul2l(q & 0x81C081C0u, Sp);
  a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
  a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
  a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
constexpr int GRAN = 1152;
template <int MODE, int NG>
__device__ __forceinline__ void stage(const unsigned char* st, int warp, int lane, const uint4 (&bq)[8][2], float (&acc)[4], uint32_t& x, uint32_t k16 = 16u) {
  const unsigned char* piece = st + warp * NG * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f}, acc4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < NG; G++) {
    const unsigned char* gr = piece + G * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
#if DQV == 3
      const uint32_t Sp = __byte_perm(sw, 0, 0x4040u | (jj * 2) | ((jj * 2 + 1) << 8)) * k16 + 0x70007000u;
      const uint32_t Sg = Sp, Sh = Sp;
#else
      const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#endif
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        if (MODE == 3) { a0 = sel4(q4, s); a1 = a0 ^ Sg; a2 = a0 ^ Sh; a3 = a0; }
#if DQV == 3
        else dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
        else dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif
        const uint4& b = bq[j][s >> 1];
        if (MODE == 2) { x ^= a0 ^ a1 ^ a2 ^ a3; continue; }
        float* c = (MODE == 1) ? ((s == 0) ? acc : (s == 1) ? acc2 : (s == 2) ? acc3 : acc4) : ((s & 1) ? acc2 : acc);
        mma16816(c, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k] + acc3[k] + acc4[k];
}
template <int MODE, int NW>
__global__ void __launch_bounds__((NW + 4) * 32, 1) bench(const unsigned char* src, int units, float* out, long long* cyc) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < 32 * GRAN / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(src)[i];
  volatile int* zero = reinterpret_cast<volatile int*>(sm + 32 * GRAN);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  if (warp >= NW) return;
  uint4 bq[8][2];
#pragma unroll
  for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane * 0x00010001u, j, 0x3f803f80u, 2); bq[j][1] = make_uint4(j, lane, 3, 0x3f803f80u); }
  float tot = 0.f; uint32_t x = 0;
  const long long t0 = clock64();
  for (int u = 0; u < units; u++) {
    const int off = *zero;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    stage<MODE, 32 / NW>(sm + off, warp, lane, bq, acc, x, 16u + (uint32_t)(units >> 30));
    tot += acc[0] + acc[1] + acc[2] + acc[3];
  }
  const long long t1 = clock64();
  if (lane == 0 && warp < 8) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  out[blockIdx.x * 256 + threadIdx.x] = tot + (float)x;
}

template <int NG>
__device__ __forceinline__ void stage2(const unsigned char* sa_, const unsigned char* sb_, int warp, int lane, const uint4 (&bq)[8][2], float (&acc)[4], float (&accb)[4]) {
  const unsigned char* pa = sa_ + warp * NG * GRAN;
  const unsigned char* pb = sb_ + warp * NG * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f}, accb2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int G = 0; G < NG; G++) {
    const unsigned char* ga = pa + G * GRAN;
    const unsigned char* gb = pb + G * GRAN;
    const uint32_t swa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint32_t swb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 qa = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      const uint32_t Sga = scale2(swa, jj * 2), Sha = scale2(swa, jj * 2 + 1);
      const uint32_t Sgb = scale2(swb, jj * 2), Shb = scale2(swb, jj * 2 + 1);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        dequant(sel4(qa, s), Sga, Sha, a0, a1, a2, a3);
        dequant(sel4(qb, s), Sgb, Shb, b0, b1, b2, b3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        mma16816((s & 1) ? accb2 : accb, b0, b1, b2, b3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) { acc[k] += acc2[k]; accb[k] += accb2[k]; }
}
template <int MODE, int NW>
__global__ void __launch_bounds__((NW + 4) * 32, 1) bench2(const unsigned char* src, int units, float* out, long long* cyc) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int i = threadIdx.x; i < 2 * 32 * GRAN / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(src)[i % (32 * GRAN / 16)];
  volatile int* zero = reinterpret_cast<volatile int*>(sm + 2 * 32 * GRAN);
  if (threadIdx.x == 0) *zero = 0;
  __syncthreads();
  if (warp >= NW) return;
  uint4 bq[8][2];
#pragma unroll
  for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane * 0x00010001u, j, 0x3f803f80u, 2); bq[j][1] = make_uint4(j, lane, 3, 0x3f803f80u); }
  float tot = 0.f;
  const long long t0 = clock64();
  for (int u = 0; u < units; u += 2) {
    const int off = *zero;
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, accb[4] = {0.f, 0.f, 0.f, 0.f};
    stage2<32 / NW>(sm + off, sm + off + 32 * GRAN, warp, lane, bq, acc, accb);
    tot += acc[0] + acc[1] + acc[2] + acc[3] + accb[0] + accb[1] + accb[2] + accb[3];
  }
  const long long t1 = clock64();
  if (lane == 0 && warp < 8) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  out[blockIdx.x * 256 + threadIdx.x] = tot;
}
template <int MODE, int NW> void L2(const unsigned char* s, int units, float* out, long long* cyc) {
  const int smem = 2 * 32 * GRAN + 64;
  cudaFuncSetAttribute(bench2<MODE, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bench2<MODE, NW><<<132, (NW + 4) * 32, smem>>>(s, units, out, cyc);
}
template <int MODE, int NW> void L(const unsigned char* s, int units, float* out, long long* cyc) {
  const int smem = 32 * GRAN + 64;
  cudaFuncSetAttribute(bench<MODE, NW>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  bench<MODE, NW><<<132, (NW + 4) * 32, smem>>>(s, units, out, cyc);
}
void run(torch::Tensor src, int64_t mode, int64_t units, torch::Tensor out, torch::Tensor cyc) {
  auto s = (const unsigned char*)src.data_ptr(); float* o = out.data_ptr<float>(); long long* c = (long long*)cyc.data_ptr();
  if (mode == 0) L<0, 8>(s, units, o, c);
  if (mode == 1) L<1, 8>(s, units, o, c);
  if (mode == 2) L<2, 8>(s, units, o, c);
  if (mode == 3) L<3, 8>(s, units, o, c);
  if (mode == 4) L<0, 16>(s, units, o, c);
  if (mode == 5) L<3, 16>(s, units, o, c);
  if (mode == 6) L2<0, 8>(s, units, o, c);
}
'''
DQVS = [int(v) for v in os.environ.get('DQVS', '0,1,2').split(',')]
MS = {v: load_inline(f'aipc2_bench_dqv{v}', cpp_sources='void run(torch::Tensor src, int64_t mode, int64_t units, torch::Tensor out, torch::Tensor cyc);',
                cuda_sources=CU, functions=['run'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '--use_fast_math', f'-DDQV={v}'], verbose=False) for v in DQVS}
src = torch.randint(0, 255, (36864,), dtype=torch.uint8, device='cuda')
out = torch.zeros(132 * 384, device='cuda'); cyc = torch.zeros(132 * 8, dtype=torch.int64, device='cuda')
modes = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3]
names = {0: 'stage_mma (2 acc)', 1: 'stage_mma (4 acc)', 2: 'decode only', 3: 'mma only', 4: 'stage_mma 16 warps', 5: 'mma only 16 warps', 6: 'paired units (8 warps)'}
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for mode in modes:
  for rep in range(3):
    for v, m in MS.items():
        m.run(src, mode, 10, out, cyc); torch.cuda.synchronize()
        m.run(src, mode, 2000, out, cyc); torch.cuda.synchronize()
        cy = cyc.float().mean().item() / 2000
        # per SMSP: 2 consumer warps x 32 words each per unit
        print(f'DQV{v} {names[mode]:22s}: {cy:7.1f} cycles per 36 KB unit = {cy / 64:5.2f} cycles per warp-word (2 warps/SMSP)', flush=True)
