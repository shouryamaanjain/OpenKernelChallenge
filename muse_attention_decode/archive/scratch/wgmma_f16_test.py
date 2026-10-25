# Validate F16 wgmma P.V with B = V (keys x dims, MN-major, 128B swizzle) and P from registers taken
# straight from an S accumulator layout.
import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <torch/extension.h>
#define DEVI __device__ __forceinline__
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEVI uint64_t desc_mn128(uint32_t saddr) {   // MN-major, 128B swizzle: SBO = 1024 B (8 K-rows), LBO unused
  return (uint64_t)((saddr >> 4) & 0x3fff) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
DEVI void wgmma_f16_n64(float (&d)[32], const uint32_t (&a)[4], uint64_t desc) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    "{%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc));
}
DEVI uint32_t f16x2(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
// P [64][64] f32 (given in S-accumulator layout per thread), V [64 keys][64 dims] fp8 -> O [64][64]
__global__ void k(const float* P, const uint8_t* V, float* O) {
  __shared__ __align__(1024) uint8_t V16[64 * 128];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  // V row k (64 dims f16 = 128 B) at k*128, 16 B chunk c at (c ^ (k & 7))
  for (int i = tid; i < 64 * 8; i += 128) {
    const int kk = i >> 3, c = i & 7;
    uint32_t w[4];
    for (int e = 0; e < 4; e++) {
      const uint16_t pair = *reinterpret_cast<const uint16_t*>(V + kk * 64 + c * 8 + 2 * e);
      uint32_t r; asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(r) : "h"(pair)); w[e] = r;
    }
    *reinterpret_cast<uint4*>(V16 + kk * 128 + ((c ^ (kk & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  // S layout: s[4i + 0] = (row g, col 8i+2t), [1] = (row g, 8i+2t+1), [2] = (row g+8, 8i+2t), [3] = (row g+8, 8i+2t+1)
  float s[32];
  for (int i = 0; i < 8; i++)
    for (int e = 0; e < 4; e++) {
      const int row = 16 * warp + g + 8 * (e >> 1), col = 8 * i + 2 * t + (e & 1);
      s[4 * i + e] = P[row * 64 + col];
    }
  float o[32];
  for (int i = 0; i < 32; i++) o[i] = 0.f;
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  for (int kk = 0; kk < 4; kk++) {
    uint32_t a[4] = {f16x2(s[4 * (2 * kk) + 0], s[4 * (2 * kk) + 1]), f16x2(s[4 * (2 * kk) + 2], s[4 * (2 * kk) + 3]),
                     f16x2(s[4 * (2 * kk + 1) + 0], s[4 * (2 * kk + 1) + 1]), f16x2(s[4 * (2 * kk + 1) + 2], s[4 * (2 * kk + 1) + 3])};
    wgmma_f16_n64(o, a, desc_mn128(smem_u32(V16 + kk * 2048)));
  }
  asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  for (int i = 0; i < 8; i++)
    for (int e = 0; e < 4; e++) {
      const int row = 16 * warp + g + 8 * (e >> 1), col = 8 * i + 2 * t + (e & 1);
      O[row * 64 + col] = o[4 * i + e];
    }
}
void run(torch::Tensor P, torch::Tensor V, torch::Tensor O) { k<<<1, 128>>>(P.data_ptr<float>(), (const uint8_t*)V.data_ptr(), O.data_ptr<float>()); }
'''
mod = load_inline("wgmma_f16_test", cpp_sources="void run(torch::Tensor P, torch::Tensor V, torch::Tensor O);", cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
P = torch.rand(64, 64, device="cuda")
V = torch.randn(64, 64, device="cuda").to(torch.float8_e4m3fn)
O = torch.zeros(64, 64, device="cuda")
mod.run(P, V.view(torch.uint8), O)
Oref = P.half().float() @ V.float()
print("O max err", (O - Oref).abs().max().item(), "rel", ((O - Oref).norm() / Oref.norm()).item())
