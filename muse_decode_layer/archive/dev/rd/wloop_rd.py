"""W-stage loop: TMA weight ring (the moe kernel's design, from muse_moe_w4a16 bench/wloop.py) vs register-direct
weights (each consumer lane loads its own codes/scales with ld.global into a PD-stage register ring; smem holds only
the token tile). Cycles per 18 KB stage (16 m-tiles x 128 K), median over warps and CTAs.
MODE 0: TMA ring, weights + token tile per slot (full wait, decode+wgmma, drain, empty arrive)
MODE 3: static slots (compute upper bound, no barriers)
MODE 10: register-direct weights, static token tile
MODE 11: register-direct weights, token tile ring by TMA (producer warp, full/empty barriers)
DRAM=1: weights stream from a large buffer (every CTA its own range) instead of a 590 KB L2-resident one.
"""
import os, sys, fcntl, statistics
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline

CU = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef PD
#define PD 4
#endif
#ifndef NSLOT_
#define NSLOT_ 4
#endif
constexpr int NSLOT = NSLOT_, GRAN = 1152, WMT = 16, WST = WMT * GRAN, STAGE = 32 * GRAN;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ bool mbar_try1(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok; }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  const long long t0 = clock64();
  while (!mbar_try1(bar, parity)) if (clock64() - t0 > 4000000000ll) asm volatile("trap;"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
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
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc); }
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32); }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
__device__ __forceinline__ uint4 ldg_na(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t ldg_na32(const void* p) {
  uint32_t v;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}
struct WR { uint4 qa0, qa1, qb0, qb1; uint32_t sa, sb; };
__device__ __forceinline__ void wr_load(WR& r, const uint8_t* stg, int m0, int m1, int lane) {
  const uint8_t* ga = stg + m0 * GRAN;
  const uint8_t* gb = stg + m1 * GRAN;
  r.qa0 = ldg_na(ga + lane * 16); r.qa1 = ldg_na(ga + 512 + lane * 16);
  r.qb0 = ldg_na(gb + lane * 16); r.qb1 = ldg_na(gb + 512 + lane * 16);
  r.sa = ldg_na32(ga + 1024 + lane * 4); r.sb = ldg_na32(gb + 1024 + lane * 4);
}
// one stage of decode + wgmma from registers (weights) and smem (token tile at byte address bt)
template <int NV>
__device__ __forceinline__ void stage_compute(const WR& r, uint32_t bt, float* acc0, float* acc1) {
  const uint64_t d0 = bdesc(bt);
  constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
  for (int jj = 0; jj < 2; jj++) {
    const uint4 qa = jj ? r.qa1 : r.qa0, qb = jj ? r.qb1 : r.qb0;
    const uint32_t Sga = scale2(r.sa, 2 * jj), Sha = scale2(r.sa, 2 * jj + 1);
    const uint32_t Sgb = scale2(r.sb, 2 * jj), Shb = scale2(r.sb, 2 * jj + 1);
#pragma unroll
    for (int s0 = 0; s0 < 4; s0 += GS) {
      uint32_t A[GS][8];
#pragma unroll
      for (int uu = 0; uu < GS; uu++) {
        dequant(sel4(qa, s0 + uu), Sga, Sha, A[uu][0], A[uu][1], A[uu][2], A[uu][3]);
        dequant(sel4(qb, s0 + uu), Sgb, Shb, A[uu][4], A[uu][5], A[uu][6], A[uu][7]);
      }
      wg_fence();
#pragma unroll
      for (int uu = 0; uu < GS; uu++) {
        const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4)));
        wgmma<NV>(acc0, A[uu][0], A[uu][1], A[uu][2], A[uu][3], desc);
        wgmma<NV>(acc1, A[uu][4], A[uu][5], A[uu][6], A[uu][7], desc);
      }
      wg_commit();
      wg_wait<1>();
    }
  }
}

template <int NV, int MODE, int DRAM>
__global__ void __launch_bounds__(384, 1) wloop(const uint8_t* src, const uint8_t* big, int units, long long* cyc, float* out) {
  extern __shared__ __align__(1024) unsigned char ring[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr int NST = 32;
  constexpr int TT = NV * 256;                         // token tile bytes per stage
  constexpr int SLOTB = (MODE >= 10) ? ((TT + 1023) / 1024 * 1024) : STAGE;
  const uint32_t ring_s = smem_u32(ring), bars_s = ring_s + NSLOT * SLOTB;
  const bool stat = MODE == 3 || MODE == 10;
  const int total = units * NST;
  // weight source of stage n for this CTA: L2-resident 16-stage buffer, or this CTA's own range of the big one
  auto wsrc = [&](int n) -> const uint8_t* {
    return DRAM ? big + ((size_t)blockIdx.x * total + n) * WST : src + (size_t)(n % 16) * STAGE;
  };
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(bars_s + s * 8, 1); mbar_init(bars_s + (NSLOT + s) * 8, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
    if (warp == 8 && lane == 0) {
      const int nload = stat ? NSLOT : total;
      for (int n = 0; n < nload; n++) {
        const int slot = n % NSLOT;
        mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
        const uint8_t* ts = src + (size_t)(n % 16) * STAGE + WST;   // token tile (L2-resident)
        if (MODE >= 10) {
          mbar_expect_tx(bars_s + slot * 8, TT);
          tma_load(ring_s + slot * SLOTB, ts, TT, bars_s + slot * 8);
        } else {
          mbar_expect_tx(bars_s + slot * 8, WST + TT);
          tma_load(ring_s + slot * SLOTB, wsrc(n), WST, bars_s + slot * 8);
          tma_load(ring_s + slot * SLOTB + WST, ts, TT, bars_s + slot * 8);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
  if (stat) {
    for (int s = 0; s < NSLOT; s++) mbar_wait(bars_s + s * 8, 0);
  }
  float tot = 0.f;
  const long long t0 = clock64();
  if constexpr (MODE >= 10) {
    WR rr[PD];
#pragma unroll
    for (int i = 0; i < PD; i++) wr_load(rr[i], wsrc(i), m0, m1, lane);
    for (int u = 0; u < units; u++) {
      float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
      for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
#pragma unroll 1
      for (int st0 = 0; st0 < NST; st0 += PD) {
#pragma unroll
        for (int i = 0; i < PD; i++) {
          const int n = u * NST + st0 + i, slot = n % NSLOT;
          WR cur = rr[i];
          if (n + PD < total) wr_load(rr[i], wsrc(n + PD), m0, m1, lane);
          if (MODE == 11) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
          stage_compute<NV>(cur, ring_s + slot * SLOTB, acc0, acc1);
          if (MODE == 11) {
            wg_wait<0>();
            mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
          }
        }
      }
      wg_wait<0>();
#pragma unroll
      for (int i = 0; i < NV / 2; i++) tot += acc0[i] + acc1[i];
    }
  } else {
    for (int u = 0; u < units; u++) {
      float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
      for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
#pragma unroll 1
      for (int st = 0; st < NST; st++) {
        const int n = u * NST + st, slot = n % NSLOT;
        if (!stat) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        const unsigned char* sl = ring + slot * SLOTB;
        WR r;
        r.sa = *reinterpret_cast<const uint32_t*>(sl + m0 * GRAN + 1024 + lane * 4);
        r.sb = *reinterpret_cast<const uint32_t*>(sl + m1 * GRAN + 1024 + lane * 4);
        r.qa0 = *reinterpret_cast<const uint4*>(sl + m0 * GRAN + lane * 16);
        r.qa1 = *reinterpret_cast<const uint4*>(sl + m0 * GRAN + 512 + lane * 16);
        r.qb0 = *reinterpret_cast<const uint4*>(sl + m1 * GRAN + lane * 16);
        r.qb1 = *reinterpret_cast<const uint4*>(sl + m1 * GRAN + 512 + lane * 16);
        stage_compute<NV>(r, ring_s + slot * SLOTB + WST, acc0, acc1);
        if (MODE != 3) {
          wg_wait<0>();
          mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
        }
      }
      wg_wait<0>();
#pragma unroll
      for (int i = 0; i < NV / 2; i++) tot += acc0[i] + acc1[i];
    }
  }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  out[blockIdx.x * 256 + threadIdx.x] = tot;
}
template <int NV, int MODE, int DRAM> void L(const uint8_t* s, const uint8_t* b, int units, long long* c, float* o, int grid) {
  constexpr int TT = NV * 256;
  constexpr int SLOTB = (MODE >= 10) ? ((TT + 1023) / 1024 * 1024) : STAGE;
  const int smem = NSLOT * SLOTB + 2 * NSLOT * 8 + 64;
  cudaFuncSetAttribute(wloop<NV, MODE, DRAM>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  wloop<NV, MODE, DRAM><<<grid, 384, smem>>>(s, b, units, c, o);
}
template <int NV, int DRAM> void LN(int mode, const uint8_t* s, const uint8_t* b, int units, long long* c, float* o, int grid) {
  if (mode == 0) L<NV, 0, DRAM>(s, b, units, c, o, grid);
  if (mode == 3) L<NV, 3, DRAM>(s, b, units, c, o, grid);
  if (mode == 10) L<NV, 10, DRAM>(s, b, units, c, o, grid);
  if (mode == 11) L<NV, 11, DRAM>(s, b, units, c, o, grid);
}
template <int NV> void LD(int dram, int mode, const uint8_t* s, const uint8_t* b, int units, long long* c, float* o, int grid) {
  if (dram) LN<NV, 1>(mode, s, b, units, c, o, grid); else LN<NV, 0>(mode, s, b, units, c, o, grid);
}
void run(torch::Tensor src, torch::Tensor big, int64_t nv, int64_t mode, int64_t dram, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid) {
  const uint8_t* s = src.data_ptr<uint8_t>(); const uint8_t* b = big.data_ptr<uint8_t>();
  long long* c = (long long*)cyc.data_ptr(); float* o = out.data_ptr<float>();
  if (nv == 16) LD<16>(dram, mode, s, b, units, c, o, grid);
  if (nv == 32) LD<32>(dram, mode, s, b, units, c, o, grid);
  if (nv == 48) LD<48>(dram, mode, s, b, units, c, o, grid);
  if (nv == 64) LD<64>(dram, mode, s, b, units, c, o, grid);
}
'''


def build(name, flags=()):
    return load_inline(name, cpp_sources='void run(torch::Tensor src, torch::Tensor big, int64_t nv, int64_t mode, int64_t dram, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid);',
                       cuda_sources=CU, functions=['run'], verbose=False,
                       extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-Xptxas=-v'] + list(flags))


if __name__ == '__main__':
    fl = [f for f in os.environ.get('WFLAGS', '').split(';') if f]
    m = build('wloop_rd_' + str(abs(hash(tuple(fl))) % 100000), fl)
    src = torch.randint(0, 256, (16 * 36864,), dtype=torch.uint8, device='cuda')
    v = src.view(16, 32, 1152)
    v[:, :, 1024:] &= 0x7F   # scale bytes: finite
    v[:, 16:, :] = (torch.randn(16, 16, 1152, device='cuda') * 0.1).to(torch.bfloat16).view(torch.uint8)[:, :, :1152]
    grid = int(os.environ.get("WGRID", "132"))
    units = int(os.environ.get("WUNITS", "8"))
    big = torch.randint(0, 256, (grid * units * 32 * 16 * 1152,), dtype=torch.uint8, device='cuda')
    bv = big.view(-1, 1152)
    bv[:, 1024:] &= 0x7F
    cyc = torch.zeros(1200, dtype=torch.int64, device='cuda'); out = torch.zeros(grid * 256, device='cuda')
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    names = {0: 'TMA ring (weights+tokens)', 3: 'static (no barriers)', 10: 'reg-direct, static tokens', 11: 'reg-direct, TMA token ring'}
    for dram in [int(x) for x in os.environ.get("WDRAM", "0,1").split(",")]:
        for nv in [int(x) for x in os.environ.get("WNV", "16,32,48,64").split(",")]:
            for mode in [int(x) for x in os.environ.get("WMODES", "0,3,10,11").split(",")]:
                if dram and mode == 3:
                    continue
                res, wall = [], []
                for rep in range(3):
                    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    m.run(src, big, nv, mode, dram, units, cyc, out, grid)
                    e1.record(); torch.cuda.synchronize()
                    res.append(cyc[:grid * 8].double().median().item() / (units * 32))
                    wall.append(e0.elapsed_time(e1) * 1e3)
                us = statistics.median(wall)
                gbs = grid * units * 32 * 16 * 1152 / (us * 1e-6) / 1e9
                print(f'{"DRAM" if dram else "L2  "} N{nv:2d} mode {mode:2d} {names[mode]:28s}: {statistics.median(res):7.1f} cyc/stage  '
                      f'{us:8.1f} us  {gbs:6.0f} GB/s weights', flush=True)
