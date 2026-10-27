"""Decode microbenchmark: moe8's E2M1 -> bf16 decode (+ optional HMMA per word) in a register loop, cycles per
warp-word per SMSP for variants. python dq_mb.py   (inside the okc container; takes the GPU lock)"""
import fcntl, torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t hmul2h(uint32_t a, uint32_t b) {   // fp16 (throughput comparison only)
  uint32_t d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ uint32_t shl_imad(uint32_t x, uint32_t k) { return x * (1u << k); }
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// V0: moe8's decode (funnel shifts on the ALU pipe)
__device__ __forceinline__ void dq0(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// V1: rotations as two IMAD shifts + LOP3 merge... (the high part via IMAD.HI = q >> (32 - k))
__device__ __forceinline__ void dq1(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  const uint32_t l10 = q * 1024u, h10 = __umulhi(q, 1024u);
  const uint32_t l13 = q * 8192u, h13 = __umulhi(q, 8192u);
  a1 = hmul2((l10 | h10) & 0x81C081C0u, Sh);
  a2 = hmul2((l13 | h13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// V2: no scale multiply (measures the decode bit ops + HMMA only)
__device__ __forceinline__ void dq2(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = q & 0x81C081C0u;
  a1 = __funnelshift_l(q, q, 10) & 0x81C081C0u;
  a2 = __funnelshift_l(q, q, 13) & 0x81C081C0u;
  a3 = ((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
}
// V3: fp16 HMUL2 instead of bf16 (throughput probe; wrong numerics, never used)
__device__ __forceinline__ void dq3(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2h(q & 0x81C081C0u, Sg);
  a1 = hmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2h(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// V4: rotations via IMAD.WIDE.U32 (fmaheavy pipe) + one LOP3 ((lo | hi) & M): moves the 2 SHF off the half-rate ALU pipe
__device__ __forceinline__ uint32_t rotm(uint32_t q, uint32_t k, uint32_t m) {
  uint64_t w; asm("mul.wide.u32 %0, %1, %2;" : "=l"(w) : "r"(q), "r"(1u << k));
  return ((uint32_t)w | (uint32_t)(w >> 32)) & m;
}
__device__ __forceinline__ void dq4(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(rotm(q, 10, 0x81C081C0u), Sh);
  a2 = hmul2(rotm(q, 13, 0x81C081C0u), Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// V5: V4 without the scale multiply
__device__ __forceinline__ void dq5(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = q & 0x81C081C0u;
  a1 = rotm(q, 10, 0x81C081C0u);
  a2 = rotm(q, 13, 0x81C081C0u);
  a3 = ((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u;
}
template <int V, int K>
__global__ void dq_kernel(const uint4* src, int iters, float* out, long long* cyc) {
  __shared__ uint4 sm[256];
  const int tid = threadIdx.x;
  sm[tid & 255] = src[tid & 255];
  __syncthreads();
  float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
  uint32_t x = 0u;
  const uint32_t Sg = 0x3f803f80u ^ (tid & 1), Sh = 0x3f803f80u;
  const uint32_t b0 = 0x3f803f80u, b1 = 0x3f803f80u;
  long long t0 = clock64();
  for (int it = 0; it < iters; it++) {
    const uint4 q4 = sm[(it * 7 + tid) & 255];
#pragma unroll
    for (int s = 0; s < 4; s++) {
      const uint32_t q = (s == 0 ? q4.x : s == 1 ? q4.y : s == 2 ? q4.z : q4.w);
      uint32_t a0, a1, a2, a3;
      if (V == 0) dq0(q, Sg, Sh, a0, a1, a2, a3);
      if (V == 1) dq1(q, Sg, Sh, a0, a1, a2, a3);
      if (V == 2) dq2(q, Sg, Sh, a0, a1, a2, a3);
      if (V == 3) dq3(q, Sg, Sh, a0, a1, a2, a3);
      if (V == 4) dq4(q, Sg, Sh, a0, a1, a2, a3);
      if (V == 5) dq5(q, Sg, Sh, a0, a1, a2, a3);
      if (K == 0) {
        x += a0 ^ a1 ^ a2 ^ a3;
      } else {
#pragma unroll
        for (int k = 0; k < K; k++) mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, b0 + k, b1);
      }
    }
  }
  long long t1 = clock64();
  if (tid == 0) cyc[blockIdx.x] = t1 - t0;
  out[blockIdx.x * blockDim.x + tid] = acc[0] + acc[1] + acc[2] + acc[3] + acc2[0] + acc2[1] + acc2[2] + acc2[3] + (float)x;
}
torch::Tensor run(int64_t v, int64_t k, int64_t warps, int64_t iters) {
  auto src = torch::randint(0, 1 << 30, {1024}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  const int G = 132, T = (int)warps * 32;
  auto out = torch::empty({G * T}, torch::dtype(torch::kFloat32).device(torch::kCUDA));
  auto cyc = torch::zeros({G}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  const uint4* s = (const uint4*)src.data_ptr<int>();
#define L(VV, KK) if (v == VV && k == KK) dq_kernel<VV, KK><<<G, T>>>(s, (int)iters, out.data_ptr<float>(), (long long*)cyc.data_ptr<int64_t>());
  L(0, 0) L(0, 1) L(0, 2) L(0, 4) L(1, 0) L(1, 1) L(2, 0) L(2, 1) L(3, 0) L(3, 1) L(4, 0) L(4, 1) L(4, 2) L(5, 0) L(5, 1)
  return cyc;
}
"""
m = load_inline("dq_mb", cpp_sources="torch::Tensor run(int64_t v, int64_t k, int64_t warps, int64_t iters);", cuda_sources=SRC,
                functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
iters = 4096
for warps in (8, 16):
    for v, k in [(0, 0), (0, 1), (0, 2), (2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (5, 0), (5, 1)]:
        m.run(v, k, warps, 64); torch.cuda.synchronize()
        cyc = m.run(v, k, warps, iters).float()
        torch.cuda.synchronize()
        # per SMSP: warps / 4 warps each doing iters x 4 words
        per = cyc.median().item() / (iters * 4 * warps / 4)
        print(f"warps {warps:2d} V{v} K{k}: {per:6.2f} cycles per warp-word per SMSP", flush=True)
