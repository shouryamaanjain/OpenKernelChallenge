"""Static W-stage compute replica: 8 warps x 2 m-tiles (kernel layout) vs 16 warps x 1 m-tile, per token variant.
usage: python bench/w16w.py   (H100; per-SM cycles carry over to the H200)"""
import os, fcntl, statistics
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline
CU = r"""
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int GRAN = 1152, WMT = 16;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint4 lds128v(const void* p) {
  uint4 v; asm volatile("ld.volatile.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(smem_u32(p)) : "memory"); return v; }
__device__ __forceinline__ uint32_t lds32v(const void* p) {
  uint32_t v; asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_u32(p)) : "memory"); return v; }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void ldsm_x4w(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K>
__device__ __forceinline__ void wg_wait() {
  asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory");
}
// wgmma m64nNk16, f32 += bf16 (A: 4 registers per thread, rows 16 * (warp % 4) + ...) x bf16 (B: shared memory)
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
template <int N>
__device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc);
}
// B tile descriptor: K-major, no swizzle, core matrices of 8 tokens x 16 B; LBO (K halves) 128 B, SBO (8-token groups) 256 B
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}

// E5M3 scale byte (sf * 2^7) -> bf16x2 of sf * 2^119 in both halves (with the 2^126 code bias,
// code * scale = value * 2^-7)
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) {
  return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}
// One lane's 8 codes of a k-step -> the 4 A registers (rows g, g+8, g, g+8), scaled. 8 integer ops: the codes of a1 /
// a2 sit at the bf16 positions rotated by 10 / 13, and a3's (bits 0-4, 16-20 minus 2, 18) reach theirs by one
// multiply: (q & 0x001B001B) * (2^2 + 2^7 + 2^12) adds three disjoint shifted copies (no carries), masked to place.
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1,
                                        uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}


template <int NV, int NW, bool MS>
__global__ void __launch_bounds__(NW * 32, 1) wk(const uint8_t* src, int iters, long long* cyc, float* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr int SB = WMT * GRAN + NV * 256;  // one stage: weights + token tile; two copies, alternating
  for (int c = 0; c < 2; c++)
    for (int i = threadIdx.x; i < SB / 16; i += NW * 32)
      reinterpret_cast<uint4*>(sm + c * SB)[i] = reinterpret_cast<const uint4*>(src)[i];
  __syncthreads();
  const uint32_t ring_s = smem_u32(sm);
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = NW == 8 ? 8 * wg + wi : 4 * wg + wi, m1 = m0 + 4;
  constexpr int NA = NW == 8 ? NV / 2 : NV / 2;
  float acc0[NA], acc1[NA];
#pragma unroll
  for (int i = 0; i < NA; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
  const long long c0 = clock64();
#pragma unroll 1
  for (int st = 0; st < iters; st++) {
    const unsigned char* sg = sm + (st & 1) * SB;
    const unsigned char* ga = sg + m0 * GRAN;
    const unsigned char* gb = sg + m1 * GRAN;
    const uint32_t sa = lds32v(ga + 1024 + lane * 4);
    const uint32_t sb = NW == 8 ? lds32v(gb + 1024 + lane * 4) : 0u;
    uint4 qa[2], qb[2];
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      qa[jj] = lds128v(ga + jj * 512 + lane * 16);
      if (NW == 8) qb[jj] = lds128v(gb + jj * 512 + lane * 16);
    }
    if constexpr (MS) {
      const uint32_t tb = ring_s + (st & 1) * SB + WMT * GRAN + (lane >> 4) * 256 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
        const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
        for (int s = 0; s < 4; s++) {
          uint32_t A[8], b0, b1, b2, b3;
          ldsm_x4w(tb + (4 * jj + s) * (NV / 8) * 256, b0, b1, b2, b3);
          dequant(sel4(qa[jj], s), Sga, Sha, A[0], A[1], A[2], A[3]);
          mma16816(acc0, A[0], A[1], A[2], A[3], b0, b1);
          mma16816(acc0 + 4, A[0], A[1], A[2], A[3], b2, b3);
          if (NW == 8) {
            dequant(sel4(qb[jj], s), Sgb, Shb, A[4], A[5], A[6], A[7]);
            mma16816(acc1, A[4], A[5], A[6], A[7], b0, b1);
            mma16816(acc1 + 4, A[4], A[5], A[6], A[7], b2, b3);
          }
        }
      }
    } else {
      const uint64_t d0 = bdesc(ring_s + (st & 1) * SB + WMT * GRAN);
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
            if (NW == 8) dequant(sel4(qb[jj], s0 + u), Sgb, Shb, A[u][4], A[u][5], A[u][6], A[u][7]);
          }
          wg_fence();
#pragma unroll
          for (int u = 0; u < GS; u++) {
            const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
            wgmma<NV>(acc0, A[u][0], A[u][1], A[u][2], A[u][3], desc);
            if (NW == 8) wgmma<NV>(acc1, A[u][4], A[u][5], A[u][6], A[u][7], desc);
          }
          wg_commit();
          wg_wait<1>();
        }
      }
      wg_wait<0>();
    }
  }
  const long long c1 = clock64();
  float t = 0.f;
#pragma unroll
  for (int i = 0; i < NA; i++) t += acc0[i] + acc1[i];
  out[blockIdx.x * NW * 32 + threadIdx.x] = t;
  if (threadIdx.x == 0) cyc[blockIdx.x] = c1 - c0;
}
template <int NV, int NW, bool MS>
void launch(torch::Tensor src, int iters, torch::Tensor cyc, torch::Tensor out) {
  const int smem = 2 * (WMT * GRAN + NV * 256);
  cudaFuncSetAttribute(wk<NV, NW, MS>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  wk<NV, NW, MS><<<132, NW * 32, smem>>>(src.data_ptr<uint8_t>(), iters, (long long*)cyc.data_ptr<int64_t>(), out.data_ptr<float>());
}
void run(torch::Tensor src, int64_t nv, int64_t nw, int64_t ms, int64_t iters, torch::Tensor cyc, torch::Tensor out) {
  const int it = (int)iters;
  if (ms) { if (nw == 8) launch<16, 8, true>(src, it, cyc, out); else launch<16, 16, true>(src, it, cyc, out); return; }
  if (nv == 16) { if (nw == 8) launch<16, 8, false>(src, it, cyc, out); else launch<16, 16, false>(src, it, cyc, out); }
  if (nv == 32) { if (nw == 8) launch<32, 8, false>(src, it, cyc, out); else launch<32, 16, false>(src, it, cyc, out); }
  if (nv == 48) { if (nw == 8) launch<48, 8, false>(src, it, cyc, out); else launch<48, 16, false>(src, it, cyc, out); }
  if (nv == 64) { if (nw == 8) launch<64, 8, false>(src, it, cyc, out); else launch<64, 16, false>(src, it, cyc, out); }
}
"""
m = load_inline("w16w_bench", cpp_sources="void run(torch::Tensor src, int64_t nv, int64_t nw, int64_t ms, int64_t iters, torch::Tensor cyc, torch::Tensor out);",
                cuda_sources=CU, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)
src = torch.randint(0, 256, (16 * 1152 + 64 * 256,), dtype=torch.uint8, device="cuda")
v = src[:16 * 1152].view(16, 1152)
v[:, 1024:] &= 0x7F
src[16 * 1152:] &= 0x3F
cyc = torch.zeros(132, dtype=torch.int64, device="cuda")
out = torch.zeros(132 * 512, device="cuda")
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
for nv, ms in ((16, 1), (16, 0), (32, 0), (48, 0), (64, 0)):
    res = []
    for nw in (8, 16):
        vals = []
        for rep in range(3):
            m.run(src, nv, nw, ms, 2000, cyc, out); torch.cuda.synchronize()
            vals.append(cyc.double().median().item() / 2000)
        res.append(sorted(vals)[1])
    print(f"N{nv} {'mma.sync' if ms else 'wgmma':8s}: 8 warps x 2 m-tiles {res[0]:7.0f} | 16 warps x 1 m-tile {res[1]:7.0f} cycles per 18 KB stage ({res[1] / res[0] - 1:+.1%})", flush=True)
