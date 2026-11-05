"""W stage replica: today's layout (2 consumer warpgroups, two m64 blocks = two m-tiles per warp) against a 4-warpgroup
layout (16 consumer warps, one m64 block per warpgroup = one m-tile per warp), same 18 KB stages (16 m-tiles x 128 K)
and token tile, TMA producer fed from L2.
MODE 0: full pipeline (wait, decode+wgmma, per-stage drain, empty arrive)
MODE 1: static data, no barriers, per-stage drain
MODE 3: static data, no barriers, no drain (compute bound)
env: WNV (16,32,64), WMODES, WNWG (2,4)"""
import os, sys, fcntl, statistics
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, os.path.dirname(__file__))
import wloop3

HDR = wloop3.CU.split('template <int NV, int MODE>\n__global__')[0]
CU = HDR + r'''
template <int NV, int NWG, int MODE>
__global__ void __launch_bounds__((NWG * 4 + 2) * 32, 1) wl4(const uint8_t* src, int units, long long* cyc, float* out) {
  extern __shared__ __align__(1024) unsigned char ring[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  constexpr int NCW = NWG * 4, MPW = 4 / NWG;  // m64 blocks (m-tiles) per warp
  const uint32_t ring_s = smem_u32(ring), bars_s = ring_s + NSLOT * STAGE;
  constexpr int NST = 32;
  constexpr uint32_t BYTES = WST + NV * 256;
  constexpr bool stat = MODE == 1 || MODE == 3;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) { mbar_init(bars_s + s * 8, 1); mbar_init(bars_s + (NSLOT + s) * 8, NCW); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = units * NST;
  if (warp >= NCW) {
    if (warp == NCW && lane == 0) {
      const int nload = stat ? NSLOT : total;
      for (int n = 0; n < nload; n++) {
        const int slot = n % NSLOT;
        mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
        mbar_expect_tx(bars_s + slot * 8, BYTES);
        const uint8_t* s = src + (size_t)(n % 16) * STAGE;
        tma_load(ring_s + slot * STAGE, s, WST, bars_s + slot * 8);
        tma_load(ring_s + slot * STAGE + WST, s + WST, NV * 256, bars_s + slot * 8);
      }
    }
    return;
  }
  const int wg = warp >> 2, wi = warp & 3;
  // m-tile of m64 block j of this warp: NWG 2 -> 8 wg + 4 j + wi (j = 0, 1); NWG 4 -> 4 wg + wi
  int mt[MPW];
#pragma unroll
  for (int j = 0; j < MPW; j++) mt[j] = (NWG == 2 ? 8 * wg + 4 * j : 4 * wg) + wi;
  if (stat) {
    for (int s = 0; s < NSLOT; s++) mbar_wait(bars_s + s * 8, 0);
  }
  float tot = 0.f;
  const long long t0 = clock64();
  for (int u = 0; u < units; u++) {
    float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
    for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
#pragma unroll 1
    for (int st = 0; st < NST; st++) {
      const int n = u * NST + st, slot = n % NSLOT;
      if (!stat) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
      const uint64_t d0 = bdesc(ring_s + slot * STAGE + WST);
      const unsigned char* ga = ring + slot * STAGE + mt[0] * GRAN;
      const unsigned char* gb = ring + slot * STAGE + mt[MPW - 1] * GRAN;
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      uint32_t sb = 0;
      if constexpr (MPW == 2) sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
      uint4 qa[2], qb[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
        if constexpr (MPW == 2) qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      }
      constexpr int GS = (NV >= 48 && MPW == 2) ? 2 : 4;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
        uint32_t Sgb = 0, Shb = 0;
        if constexpr (MPW == 2) { Sgb = scale2(sb, 2 * jj); Shb = scale2(sb, 2 * jj + 1); }
#pragma unroll
        for (int s0 = 0; s0 < 4; s0 += GS) {
          uint32_t A[GS][8];
#pragma unroll
          for (int uu = 0; uu < GS; uu++) {
            dequant(sel4(qa[jj], s0 + uu), Sga, Sha, A[uu][0], A[uu][1], A[uu][2], A[uu][3]);
            if constexpr (MPW == 2) dequant(sel4(qb[jj], s0 + uu), Sgb, Shb, A[uu][4], A[uu][5], A[uu][6], A[uu][7]);
          }
          wg_fence();
#pragma unroll
          for (int uu = 0; uu < GS; uu++) {
            const uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) | (uint32_t)((uint32_t)d0 + (uint32_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4)));
            wgmma<NV>(acc0, A[uu][0], A[uu][1], A[uu][2], A[uu][3], desc);
            if constexpr (MPW == 2) wgmma<NV>(acc1, A[uu][4], A[uu][5], A[uu][6], A[uu][7], desc);
          }
          wg_commit();
          wg_wait<1>();
        }
      }
      if (MODE != 3) wg_wait<0>();
      if (MODE == 0) mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    }
    if (MODE == 3) wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NV / 2; i++) tot += acc0[i] + (MPW == 2 ? acc1[i] : 0.f);
  }
  const long long t1 = clock64();
  if (lane == 0) cyc[blockIdx.x * 16 + warp] = t1 - t0;
  out[blockIdx.x * 512 + threadIdx.x] = tot;
}
template <int NV, int NWG, int MODE> void L4(const uint8_t* s, int units, long long* c, float* o, int grid) {
  const int smem = NSLOT * STAGE + 2 * NSLOT * 8 + 128;
  cudaFuncSetAttribute(wl4<NV, NWG, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  wl4<NV, NWG, MODE><<<grid, (NWG * 4 + 2) * 32, smem>>>(s, units, c, o);
}
template <int NV, int NWG> void LM(int mode, const uint8_t* s, int units, long long* c, float* o, int grid) {
  if (mode == 0) L4<NV, NWG, 0>(s, units, c, o, grid);
  if (mode == 1) L4<NV, NWG, 1>(s, units, c, o, grid);
  if (mode == 3) L4<NV, NWG, 3>(s, units, c, o, grid);
}
template <int NV> void LW(int nwg, int mode, const uint8_t* s, int units, long long* c, float* o, int grid) {
  if (nwg == 2) LM<NV, 2>(mode, s, units, c, o, grid);
  if (nwg == 4) LM<NV, 4>(mode, s, units, c, o, grid);
}
void run4(torch::Tensor src, int64_t nv, int64_t nwg, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid) {
  const uint8_t* s = src.data_ptr<uint8_t>(); long long* c = (long long*)cyc.data_ptr(); float* o = out.data_ptr<float>();
  if (nv == 16) LW<16>(nwg, mode, s, units, c, o, grid);
  if (nv == 32) LW<32>(nwg, mode, s, units, c, o, grid);
  if (nv == 64) LW<64>(nwg, mode, s, units, c, o, grid);
}
'''

if __name__ == '__main__':
    m = load_inline('wloop4wg_d', cpp_sources='void run4(torch::Tensor src, int64_t nv, int64_t nwg, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid);',
                    cuda_sources=CU, functions=['run4'], verbose=False,
                    extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a', '-Xptxas=-v'])
    src = torch.randint(0, 256, (16 * 36864,), dtype=torch.uint8, device='cuda')
    v = src.view(16, 32, 1152)
    v[:, :, 1024:] &= 0x7F
    v[:, 16:, :] = (torch.randn(16, 16, 1152, device='cuda') * 0.1).to(torch.bfloat16).view(torch.uint8)[:, :, :1152]
    grid = int(os.environ.get('WGRID', '132'))
    cyc = torch.zeros(132 * 16, dtype=torch.int64, device='cuda'); out = torch.zeros(132 * 512, device='cuda')
    units = 8
    lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
    names = {0: 'pipeline', 1: 'static, drain', 3: 'static, no drain'}
    for nv in [int(x) for x in os.environ.get('WNV', '16,32,64').split(',')]:
        for nwg in [int(x) for x in os.environ.get('WNWG', '2,4').split(',')]:
            for mode in [int(x) for x in os.environ.get('WMODES', '0,1,3').split(',')]:
                res = []
                for rep in range(3):
                    cyc.zero_()
                    m.run4(src, nv, nwg, mode, units, cyc, out, grid); torch.cuda.synchronize()
                    cv = cyc.view(132, 16)[:grid, :nwg * 4].double()
                    res.append(cv.median().item() / (units * 32))
                print(f'N{nv:2d} NWG {nwg} mode {mode} {names[mode]:17s}: {statistics.median(res):7.1f} cycles/stage', flush=True)
