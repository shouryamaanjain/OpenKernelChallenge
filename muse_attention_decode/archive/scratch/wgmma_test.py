# Validate FP8 wgmma building blocks: S = Q K^T (A=Q in registers, B=K in smem, K-major, 64B swizzle)
# and O = P V (A=P in registers with the key permutation, B=V^T in smem, K-major 64B swizzle, N=72
# with 8 ones rows giving row sums).
import torch
from torch.utils.cpp_extension import load_inline
src = r'''
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>
#define DEVI __device__ __forceinline__
DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// K-major, 64-byte rows, 64B swizzle: SBO = 512 B (8 rows), LBO unused (1)
DEVI uint64_t desc_sw64(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr >> 4) & 0x3fff);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
DEVI void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
DEVI void wgmma_64x64x32(float (&d)[32], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc), "r"(scale_d));
}
DEVI void wgmma_64x72x32(float (&d)[36], const uint32_t (&a)[4], uint64_t desc, int scale_d) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
    "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc), "r"(scale_d));
}
// one warpgroup. Q [64][64] fp8, K [64][64] fp8, P [64][64] fp8 (given), V [64][64] fp8.
// outputs S [64][64] f32 and O [64][72] f32 (O[:, 64..71] = row sums of P).
__global__ void k(const uint8_t* Q, const uint8_t* K, const uint8_t* P, const uint8_t* V, float* S, float* O) {
  __shared__ __align__(1024) uint8_t Ks[64 * 64];
  __shared__ __align__(1024) uint8_t Vt[72 * 64];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  // K rows into 64B-swizzled K-major layout: chunk c of row n at n*64 + ((c ^ ((n>>1)&3))*16)
  for (int i = tid; i < 64 * 4; i += 128) {
    const int n = i >> 2, c = i & 3;
    *reinterpret_cast<uint4*>(Ks + n * 64 + ((c ^ ((n >> 1) & 3)) << 4)) = reinterpret_cast<const uint4*>(K + n * 64)[c];
  }
  // V^T rows (dim d, 64 logical keys) with the key permutation pi within each 32-key step:
  // logical l = 16*hi + 4*tt + e  <->  key 16*hi + 8*(e>>1) + 2*tt + (e&1)
  for (int i = tid; i < 64 * 64; i += 128) {
    const int d = i >> 6, l = i & 63;
    const int kk = l >> 5, ll = l & 31, hi = ll >> 4, tt = (ll >> 2) & 3, e = ll & 3;
    const int key = 32 * kk + 16 * hi + 8 * (e >> 1) + 2 * tt + (e & 1);
    const int c = l >> 4, byte = l & 15;
    Vt[d * 64 + ((c ^ ((d >> 1) & 3)) << 4) + byte] = V[key * 64 + d];
  }
  for (int i = tid; i < 8 * 64; i += 128) {   // ones rows 64..71
    const int d = 64 + (i >> 6), l = i & 63, c = l >> 4, byte = l & 15;
    Vt[d * 64 + ((c ^ ((d >> 1) & 3)) << 4) + byte] = 0x38;
  }
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  __syncthreads();
  // A = Q rows 16*warp + g (+8), k-step ks: a0 = row g dims 32ks+4t..+3, a1 = row g+8, a2 = row g dims 32ks+16+4t.., a3
  uint32_t qa[2][4];
  for (int ks = 0; ks < 2; ks++) {
    const int r0 = 16 * warp + g, r1 = r0 + 8;
    qa[ks][0] = *reinterpret_cast<const uint32_t*>(Q + r0 * 64 + 32 * ks + 4 * t);
    qa[ks][1] = *reinterpret_cast<const uint32_t*>(Q + r1 * 64 + 32 * ks + 4 * t);
    qa[ks][2] = *reinterpret_cast<const uint32_t*>(Q + r0 * 64 + 32 * ks + 16 + 4 * t);
    qa[ks][3] = *reinterpret_cast<const uint32_t*>(Q + r1 * 64 + 32 * ks + 16 + 4 * t);
  }
  float s[32];
  for (int i = 0; i < 32; i++) s[i] = 0.f;
  wg_fence();
  wgmma_64x64x32(s, qa[0], desc_sw64(smem_u32(Ks)), 0);
  wgmma_64x64x32(s, qa[1], desc_sw64(smem_u32(Ks + 32)), 1);
  wg_commit(); wg_wait0();
  // S layout: s[4i + 0] = (row g, col 8i+2t), [1] = (row g, 8i+2t+1), [2] = (row g+8, 8i+2t), [3] = (row g+8, 8i+2t+1)
  for (int i = 0; i < 8; i++)
    for (int e = 0; e < 4; e++) {
      const int row = 16 * warp + g + 8 * (e >> 1), col = 8 * i + 2 * t + (e & 1);
      S[row * 64 + col] = s[4 * i + e];
    }
  // P A-fragments from P (given, fp8) laid out as if it came from S's C layout:
  // k-step kk: a0 = row g keys {2t, 2t+1} of n-block 4kk and {2t, 2t+1} of 4kk+1, a1 = row g+8, a2/a3 = n-blocks 4kk+2, 4kk+3
  uint32_t pa[2][4];
  for (int kk = 0; kk < 2; kk++)
    for (int hf = 0; hf < 2; hf++) {
      const int row = 16 * warp + g + 8 * hf;
      auto pb = [&](int nb, int e) { return (uint32_t)P[row * 64 + 8 * nb + 2 * t + e]; };
      pa[kk][hf] = pb(4 * kk, 0) | (pb(4 * kk, 1) << 8) | (pb(4 * kk + 1, 0) << 16) | (pb(4 * kk + 1, 1) << 24);
      pa[kk][2 + hf] = pb(4 * kk + 2, 0) | (pb(4 * kk + 2, 1) << 8) | (pb(4 * kk + 3, 0) << 16) | (pb(4 * kk + 3, 1) << 24);
    }
  float o[36];
  for (int i = 0; i < 36; i++) o[i] = 0.f;
  wg_fence();
  wgmma_64x72x32(o, pa[0], desc_sw64(smem_u32(Vt)), 0);
  wgmma_64x72x32(o, pa[1], desc_sw64(smem_u32(Vt + 32)), 1);
  wg_commit(); wg_wait0();
  for (int i = 0; i < 9; i++)
    for (int e = 0; e < 4; e++) {
      const int row = 16 * warp + g + 8 * (e >> 1), col = 8 * i + 2 * t + (e & 1);
      O[row * 72 + col] = o[4 * i + e];
    }
}
void run(torch::Tensor Q, torch::Tensor K, torch::Tensor P, torch::Tensor V, torch::Tensor S, torch::Tensor O) {
  k<<<1, 128>>>((const uint8_t*)Q.data_ptr(), (const uint8_t*)K.data_ptr(), (const uint8_t*)P.data_ptr(), (const uint8_t*)V.data_ptr(),
                S.data_ptr<float>(), O.data_ptr<float>());
}
'''
mod = load_inline("wgmma_test", cpp_sources="void run(torch::Tensor Q, torch::Tensor K, torch::Tensor P, torch::Tensor V, torch::Tensor S, torch::Tensor O);",
                  cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
f8 = torch.float8_e4m3fn
Q = torch.randn(64, 64, device="cuda").to(f8); K = torch.randn(64, 64, device="cuda").to(f8)
P = torch.rand(64, 64, device="cuda").to(f8); V = torch.randn(64, 64, device="cuda").to(f8)
S = torch.zeros(64, 64, device="cuda"); O = torch.zeros(64, 72, device="cuda")
mod.run(Q.view(torch.uint8), K.view(torch.uint8), P.view(torch.uint8), V.view(torch.uint8), S, O)
Sref = Q.float() @ K.float().T
Oref = P.float() @ V.float()
print("S max err", (S - Sref).abs().max().item(), "rel", ((S - Sref).norm() / Sref.norm()).item())
print("O max err", (O[:, :64] - Oref).abs().max().item(), "rel", ((O[:, :64] - Oref).norm() / Oref.norm()).item())
print("rowsum err", (O[:, 64:] - P.float().sum(1, keepdim=True)).abs().max().item())
