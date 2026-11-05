// agent_router3 ARCHIVED EXPERIMENT (not used by any candidate): rtxp (x resident, 32-expert passes) and rtxh (W
// resident, token passes) -- variants of src/rtx.cu that try to hide all but the last pass's TMA reduce behind the
// next pass's loads. Both lose on the H100 (m=128: rtxp 7.7-13 us, rtxh 8.7-12 us vs rtx 5.5-6.1; m=256: 11-15 us vs
// rtx 7.7-8.8): with everything a pass needs in flight at once no stage completes early, and the later pass's loads
// queue behind (rtxp: W ring refills wait on pass-0 progress; rtxh: pass-1 x ring latency-bound). Included after
// src/rtx.cu (same namespace helpers) by scratch/agent_router3/common3.py for experiments only.
namespace rtx {
// ---------------------------------------------------------------------------------------------------------------------
// rtxp: x resident, expert passes. A CTA owns token tile tt (NT tokens), K range ks (KBC k-blocks) and a group of EP
// 32-expert tiles; its x tile for the whole K range is loaded once (KBC boxes, resident), the W tiles stream through a
// WSTG-deep ring in pass order (pass p = 32-expert tile p of the group, ES = 1 interleaved hi / lo rows), and every
// pass's partial (32 experts x NT tokens, hi + lo folded in registers) is TMA-reduced into out while the next pass
// computes (one staging buffer: a pass's reduce has long read it when the next pass ends), so only the last pass's
// reduce is exposed. Same epoch protocol / helper warp as
// kern. Grid: token tiles x (8 / EP) groups x KS K ranges (consecutive blockIdx = K ranges of one tile).
template <int NT, int EP, int KBC, int WSTG>
struct GeoP {
  static constexpr int XT = NT * 128;                  // one x k-block
  static constexpr int WT = 64 * 128;                  // one interleaved 32-expert W k-block
  static constexpr int XB = KBC * XT;                  // resident x
  static constexpr int WB = WSTG * WT;                 // W ring
  static constexpr int OB = 32 * NT * 4;               // the staging buffer (reused by every pass)
  static constexpr int AREA = XB + WB + OB;
  static constexpr int SMEM = 1024 + AREA + (KBC + WSTG + 2) * 8 + 64;
  static_assert(SMEM <= 232448, "shared memory");
};

template <int NT, int EP, int KBC, int WSTG>
__global__ void __launch_bounds__(160, 1)
kernp(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
      float* __restrict__ out, unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, int KS,
      const __grid_constant__ CUtensorMap xmapt, int xtbt, long long* __restrict__ tl, int abl, int opt) {
  using GG = GeoP<NT, EP, KBC, WSTG>;
  constexpr int NG = 8 / EP, NU = EP * KBC;            // expert groups, W units (pass-major)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sx = s2u(smem), sw = sx + GG::XB, so = sw + GG::WB;
  uint64_t* xfull = (uint64_t*)(smem + GG::AREA);
  uint64_t* wfull = xfull + KBC;
  uint64_t* epb = wfull + WSTG;
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const int ks = blockIdx.x % KS, tile = blockIdx.x / KS;
  const int eg = tile % NG, t0 = (tile / NG) * NT, e0 = eg * 32 * EP, kb0 = ks * KBC;
  const bool tl_ = tl != nullptr;
  if (tl_ && tid == 0) tl[blockIdx.x * 8 + 0] = gtime();
  const bool tail = t0 + NT > m;
  auto issue_x = [&](int kb) {
    const uint32_t bar = s2u(&xfull[kb]);
    if (abl & 4) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); return; }
    mbar_expect_tx(bar, tail ? (uint32_t)xtbt : (uint32_t)GG::XT);
    tma_2d(sx + kb * GG::XT, tail ? &xmapt : &xmap, (kb0 + kb) * 64, t0, bar);
  };
  auto issue_w = [&](int u) {   // unit u = pass u / KBC, k-block u % KBC
    const uint32_t bar = s2u(&wfull[u % WSTG]);
    if (abl & 8) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); return; }
    mbar_expect_tx(bar, (uint32_t)GG::WT);
    tma_2d(sw + (u % WSTG) * GG::WT, &wmap, 0, ((eg * EP + u / KBC) * 128 + kb0 + u % KBC) * 64, bar);
  };
  int nxt = 0;   // next W unit to issue (thread 0)
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int i = 0; i < KBC; i++) mbar_init(s2u(&xfull[i]), 1);
    for (int i = 0; i < WSTG; i++) mbar_init(s2u(&wfull[i]), 1);
    mbar_init(s2u(epb), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < (KBC > WSTG ? KBC : WSTG); i++) {   // interleaved: x k-block i with W unit i
      if (i < KBC) issue_x(i);
      if (i < WSTG && i < NU) { issue_w(i); nxt = i + 1; }
    }
  }
  __syncthreads();
  if (w == 4) {   // helper warp: epoch, zeroing (K range 0) or polling (others)
    unsigned ep = 0;
    if (l == 0) ep = atomicAdd(tick + blockIdx.x, 1u) + 1u;
    ep = __shfl_sync(0xffffffffu, ep, 0);
    if (ks == 0) {
      const int rows = min(NT, m - t0);
      for (int q = l; q < rows * (8 * EP); q += 32) {
        const int t = q / (8 * EP), c4 = q % (8 * EP);
        *(float4*)(out + (size_t)(t0 + t) * 256 + e0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncwarp();
      if (l == 0) {
        __threadfence();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(ep) : "memory");
      }
    } else if (l == 0) {
      unsigned v;
      long long spins = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
        if (++spins > (1ll << 26)) __trap();
      } while ((int)(v - ep) < 0);
    }
    if (l == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epb)) : "memory");
    return;
  }
  const int RB = (opt & 15) ? 1 << (opt & 15) : 32, NRB = NT / RB;
  float acc[NT / 2];
#pragma unroll 1
  for (int p = 0; p < EP; p++) {
#pragma unroll
    for (int i = 0; i < NT / 2; i++) acc[i] = 0.f;
#pragma unroll 1
    for (int kb = 0; kb < KBC; kb++) {
      const int u = p * KBC + kb;
      if (p == 0) mbar_wait(s2u(&xfull[kb]), 0);
      mbar_wait(s2u(&wfull[u % WSTG]), (u / WSTG) & 1);
      if (tl_ && tid == 0 && u == 0) tl[blockIdx.x * 8 + 1] = gtime();
      if (tl_ && tid == 0 && u == NU - 1) tl[blockIdx.x * 8 + 2] = gtime();
      const uint32_t wa = sw + (u % WSTG) * GG::WT, xa = sx + kb * GG::XT;
#pragma unroll
      for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
      wg_fence();
      if (!(abl & 1)) {
#pragma unroll
        for (int k = 0; k < 4; k++) wgmma_ss<NT>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32));
      }
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
      if (tid == 0) while (nxt < NU && nxt - WSTG <= u - 1) issue_w(nxt++);   // units <= u - 1 retired
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NT / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    if (tid == 0) while (nxt < NU && nxt - WSTG <= p * KBC + KBC - 1) issue_w(nxt++);
    if (abl & 2) continue;
    // the staging buffer: the reduce of pass p - 1 must have finished reading it
    float* stg = (float*)(smem + GG::XB + GG::WB);
    if (p >= 1 && tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (p >= 1) asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tl_ && tid == 0 && p == EP - 1) tl[blockIdx.x * 8 + 3] = gtime();
    // d[4j + c] (row 16 w + l / 4: hi) + d[4j + 2 + c] (row + 8: lo) = expert 8 w + l / 4, token 8 j + 2 (l % 4) + c
#pragma unroll
    for (int j = 0; j < NT / 8; j++)
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int e = 8 * w + (l >> 2), t = 8 * j + 2 * (l & 3) + c, ch = e >> 2;
        stg[t * 32 + ((ch ^ (t & 7)) << 2) + (e & 3)] = acc[4 * j + c] + acc[4 * j + 2 + c];
      }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid == 0) {
      if (p == 0) {
        if (tl_) tl[blockIdx.x * 8 + 4] = gtime();
        mbar_wait(s2u(epb), 0);   // the output block is zeroed for this call (helper warp)
        asm volatile("fence.proxy.async.global;" ::: "memory");
        if (tl_) tl[blockIdx.x * 8 + 5] = gtime();
      }
      const int rot = ks % NRB;
      for (int i = 0; i < NRB; i++) {
        const int rb = (i + rot) % NRB;
        if (t0 + rb * RB >= m) continue;
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(e0 + 32 * p), "r"(t0 + rb * RB), "r"(s2u(stg + rb * RB * 32)) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  }
  if (abl & 2) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < NT / 2; i++) a += acc[i];
    if (a == -1.2345f) out[tid] = a;
    return;
  }
  if (tid == 0) {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    if (tl_) tl[blockIdx.x * 8 + 6] = gtime();
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// rtxh: W resident, token passes. A CTA owns 32 experts (ES = 1 interleaved hi / lo rows), K range ks (KBC k-blocks)
// and TP x NTP tokens; x streams through an XSTG-deep ring in pass order (unit u = pass u / KBC, k-block u % KBC: NTP
// tokens x 64 k); pass 0's units also bring their W k-block (same barrier) into a resident W area that later passes
// reuse, so pass p's partial (32 experts x NTP tokens, folded in registers) is TMA-reduced into out while the x of pass
// p + 1 is still arriving; only the last pass's reduce is exposed. Same epoch protocol / helper warp as kern. Grid: token super-tiles (TP NTP tokens) x 8
// expert tiles x KS K ranges (consecutive blockIdx = K ranges of one tile).
template <int NTP, int TP, int KBC, int XSTG>
struct GeoH {
  static constexpr int XT = NTP * 128;                 // one x unit
  static constexpr int WT = 64 * 128;                  // one interleaved 32-expert W k-block
  static constexpr int WB = KBC * WT;                  // resident W
  static constexpr int XB = XSTG * XT;                 // x ring
  static constexpr int OB = 32 * NTP * 4;              // the staging buffer (reused by every pass)
  static constexpr int AREA = WB + XB + OB;
  static constexpr int SMEM = 1024 + AREA + (XSTG + 2) * 8 + 64;
  static_assert(SMEM <= 232448, "shared memory");
};

template <int NTP, int TP, int KBC, int XSTG>
__global__ void __launch_bounds__(160, 1)
kernh(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, const __grid_constant__ CUtensorMap omap,
      float* __restrict__ out, unsigned* __restrict__ tick, unsigned* __restrict__ ready, int m, int KS,
      const __grid_constant__ CUtensorMap xmapt, int xtbt, long long* __restrict__ tl, int abl, int opt) {
  using GG = GeoH<NTP, TP, KBC, XSTG>;
  constexpr int NU = TP * KBC;                         // x units (pass-major)
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sw = s2u(smem), sx = sw + GG::WB;
  uint64_t* xfull = (uint64_t*)(smem + GG::AREA);
  uint64_t* epb = xfull + XSTG;
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  const int ks = blockIdx.x % KS, tile = blockIdx.x / KS;
  const int et = tile % 8, t0 = (tile / 8) * (TP * NTP), e0 = et * 32, kb0 = ks * KBC;
  const bool tl_ = tl != nullptr;
  if (tl_ && tid == 0) tl[blockIdx.x * 8 + 0] = gtime();
  auto issue_x = [&](int u) {   // unit u = pass u / KBC, k-block u % KBC (pass 0 also brings W k-block u)
    const uint32_t bar = s2u(&xfull[u % XSTG]);
    const int tp = t0 + (u / KBC) * NTP, rows = m - tp;
    const bool tl2 = rows < NTP;
    const uint32_t xb = ((abl & 4) || rows <= 0) ? 0u : (tl2 ? (uint32_t)xtbt : (uint32_t)GG::XT);
    const uint32_t wb = (u < KBC && !(abl & 8)) ? (uint32_t)GG::WT : 0u;
    if (xb + wb == 0) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); return; }
    mbar_expect_tx(bar, xb + wb);
    if (wb) tma_2d(sw + u * GG::WT, &wmap, 0, (et * 128 + kb0 + u) * 64, bar);
    if (xb) tma_2d(sx + (u % XSTG) * GG::XT, tl2 ? &xmapt : &xmap, (kb0 + u % KBC) * 64, tp, bar);
  };
  int nxt = 0;   // next x unit to issue (thread 0)
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    for (int i = 0; i < XSTG; i++) mbar_init(s2u(&xfull[i]), 1);
    mbar_init(s2u(epb), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int i = 0; i < XSTG && i < NU; i++) { issue_x(i); nxt = i + 1; }
  }
  __syncthreads();
  if (w == 4) {   // helper warp: epoch, zeroing (K range 0) or polling (others)
    unsigned ep = 0;
    if (l == 0) ep = atomicAdd(tick + blockIdx.x, 1u) + 1u;
    ep = __shfl_sync(0xffffffffu, ep, 0);
    if (ks == 0) {
      const int rows = min(TP * NTP, m - t0);
      for (int q = l; q < rows * 8; q += 32) {
        const int t = q / 8, c4 = q % 8;
        *(float4*)(out + (size_t)(t0 + t) * 256 + e0 + 4 * c4) = make_float4(0.f, 0.f, 0.f, 0.f);
      }
      __syncwarp();
      if (l == 0) {
        __threadfence();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ready + tile), "r"(ep) : "memory");
      }
    } else if (l == 0) {
      unsigned v;
      long long spins = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ready + tile) : "memory");
        if (++spins > (1ll << 26)) __trap();
      } while ((int)(v - ep) < 0);
    }
    if (l == 0) asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epb)) : "memory");
    return;
  }
  const int RB = (opt & 15) ? 1 << (opt & 15) : 32, NRB = NTP / RB;
  float* stg = (float*)(smem + GG::WB + GG::XB);
  float acc[NTP / 2];
#pragma unroll 1
  for (int p = 0; p < TP; p++) {
    const int tp = t0 + p * NTP;
#pragma unroll
    for (int i = 0; i < NTP / 2; i++) acc[i] = 0.f;
#pragma unroll 1
    for (int kb = 0; kb < KBC; kb++) {
      const int u = p * KBC + kb;
      mbar_wait(s2u(&xfull[u % XSTG]), (u / XSTG) & 1);
      if (tl_ && tid == 0 && u == 0) tl[blockIdx.x * 8 + 1] = gtime();
      if (tl_ && tid == 0 && u == NU - 1) tl[blockIdx.x * 8 + 2] = gtime();
      const uint32_t wa = sw + kb * GG::WT, xa = sx + (u % XSTG) * GG::XT;
#pragma unroll
      for (int i = 0; i < NTP / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
      wg_fence();
      if (!(abl & 1) && tp < m) {
#pragma unroll
        for (int k = 0; k < 4; k++) wgmma_ss<NTP>(acc, make_desc(wa + k * 32), make_desc(xa + k * 32));
      }
      wg_commit();
      wg_wait<1>();
#pragma unroll
      for (int i = 0; i < NTP / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
      if (tid == 0) while (nxt < NU && nxt - XSTG <= u - 1) issue_x(nxt++);   // units <= u - 1 retired
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < NTP / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    if (tid == 0) while (nxt < NU && nxt - XSTG <= p * KBC + KBC - 1) issue_x(nxt++);
    if ((abl & 2) || tp >= m) continue;
    // the staging buffer: the reduce of the previous pass must have finished reading it
    if (p >= 1 && tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
    if (p >= 1) asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tl_ && tid == 0 && p == TP - 1) tl[blockIdx.x * 8 + 3] = gtime();
#pragma unroll
    for (int j = 0; j < NTP / 8; j++)
#pragma unroll
      for (int c = 0; c < 2; c++) {
        const int e = 8 * w + (l >> 2), t = 8 * j + 2 * (l & 3) + c, ch = e >> 2;
        stg[t * 32 + ((ch ^ (t & 7)) << 2) + (e & 3)] = acc[4 * j + c] + acc[4 * j + 2 + c];
      }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 1, 128;" ::: "memory");
    if (tid == 0) {
      if (p == 0) {
        if (tl_) tl[blockIdx.x * 8 + 4] = gtime();
        mbar_wait(s2u(epb), 0);   // the output block is zeroed for this call (helper warp)
        asm volatile("fence.proxy.async.global;" ::: "memory");
        if (tl_) tl[blockIdx.x * 8 + 5] = gtime();
      }
      const int rot = ks % NRB;
      for (int i = 0; i < NRB; i++) {
        const int rb = (i + rot) % NRB;
        if (tp + rb * RB >= m) continue;
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
                     :: "l"((uint64_t)&omap), "r"(e0), "r"(tp + rb * RB), "r"(s2u(stg + rb * RB * 32)) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  }
  if (abl & 2) {
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < NTP / 2; i++) a += acc[i];
    if (a == -1.2345f) out[tid] = a;
    return;
  }
  if (tid == 0) {
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    if (tl_) tl[blockIdx.x * 8 + 6] = gtime();
  }
}
}  // namespace rtx

#ifndef RTXP_LIST
#define RTXP_LIST RTXPL(128, 2, 4, 6) RTXPL(128, 2, 4, 4) RTXPL(128, 1, 8, 6) RTXPL(128, 2, 8, 8) RTXPL(128, 2, 8, 6) \
                  RTXPL(128, 4, 4, 8)
#endif
// rtxp: wp = the ES = 1 interleaved pack ([8][128 kb][4][hi 8 | lo 8][64]); x BF16 [m, 8192]; out FP32 [m, 256];
// tick int32 [>= grid]; ready int32 [>= tiles]; tl int64 [grid * 8] or empty; PROMO as rtx_run
void rtxp_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
              int64_t NT, int64_t EP, int64_t KBC, int64_t WSTG, int64_t PROMO, int64_t ABL) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 8192 && wp.numel() == (int64_t)256 * 8192 * 2, "rtxp: router shape");
  TORCH_CHECK(128 % KBC == 0 && 8 % EP == 0, "rtxp: KBC must divide 128, EP 8");
  const int KS = 128 / (int)KBC, NG = 8 / (int)EP;
  const int mtiles = (m + (int)NT - 1) / (int)NT, tiles = mtiles * NG, G = tiles * KS;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= tiles, "rtxp: tick / ready too small");
  const int opt = (int)(PROMO >> 12), promo = (int)(PROMO & 4095), rbr = (opt & 15) ? 1 << (opt & 15) : 32;
  TORCH_CHECK(rbr <= NT && rbr <= 256, "rtxp: reduce chunk rows");
  CUtensorMap xmap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x.data_ptr(), m, K, 2, 64, (int)NT, promo);
  const int rt = m - (mtiles - 1) * (int)NT, bt = rt < (int)NT ? ((rt + 7) & ~7) : (int)NT;
  CUtensorMap xmapt = bt < (int)NT ? rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x.data_ptr(), m, K, 2, 64, bt, promo) : xmap;
  CUtensorMap wmap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, wp.data_ptr(), (int64_t)256 * 8192 * 2 / 64, 64, 2, 64, 64, promo);
  CUtensorMap omap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, out.data_ptr(), m, 256, 4, 32, rbr, 0);
  long long* tlp = tl.numel() >= (int64_t)G * 8 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTXPL(nt, ep, kbc, wstg)                                                                                   \
  if (NT == nt && EP == ep && KBC == kbc && WSTG == wstg) {                                                         \
    using GG = rtx::GeoP<nt, ep, kbc, wstg>;                                                                        \
    auto kf = rtx::kernp<nt, ep, kbc, wstg>;                                                                        \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, 160, GG::SMEM, st>>>(xmap, wmap, omap, out.data_ptr<float>(), (unsigned*)tick.data_ptr(),               \
                                 (unsigned*)ready.data_ptr(), m, KS, xmapt, bt * 128, tlp, (int)ABL, opt);          \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtxp launch: ", cudaGetErrorString(e));                                          \
    return;                                                                                                         \
  }
  RTXP_LIST
  TORCH_CHECK(false, "rtxp: no instantiation for NT=", NT, " EP=", EP, " KBC=", KBC, " WSTG=", WSTG);
}

#ifndef RTXH_LIST
#define RTXH_LIST RTXHL(128, 2, 8, 4) RTXHL(128, 2, 8, 6) RTXHL(64, 2, 8, 4) RTXHL(64, 2, 8, 6)
#endif
// rtxh: wp = the ES = 1 interleaved pack; x BF16 [m, 8192]; out FP32 [m, 256]; tick int32 [>= grid];
// ready int32 [>= tiles]; tl int64 [grid * 8] or empty; PROMO as rtx_run. A super-tile covers TP x NTP tokens.
void rtxh_run(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor tick, torch::Tensor ready, torch::Tensor tl,
              int64_t NTP, int64_t TP, int64_t KBC, int64_t XSTG, int64_t PROMO, int64_t ABL) {
  const int m = x.size(0), K = x.size(1);
  TORCH_CHECK(K == 8192 && wp.numel() == (int64_t)256 * 8192 * 2, "rtxh: router shape");
  TORCH_CHECK(128 % KBC == 0, "rtxh: KBC must divide 128");
  const int KS = 128 / (int)KBC, ST = (int)(NTP * TP);
  const int mtiles = (m + ST - 1) / ST, tiles = mtiles * 8, G = tiles * KS;
  TORCH_CHECK(tick.numel() >= G && ready.numel() >= tiles, "rtxh: tick / ready too small");
  const int opt = (int)(PROMO >> 12), promo = (int)(PROMO & 4095), rbr = (opt & 15) ? 1 << (opt & 15) : 32;
  TORCH_CHECK(rbr <= NTP && rbr <= 256, "rtxh: reduce chunk rows");
  CUtensorMap xmap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x.data_ptr(), m, K, 2, 64, (int)NTP, promo);
  // the one partial x unit (rows of the last pass that exists): box = ceil8 of its rows
  const int rt = m % (int)NTP, bt = rt ? ((rt + 7) & ~7) : (int)NTP;
  CUtensorMap xmapt = rt ? rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x.data_ptr(), m, K, 2, 64, bt, promo) : xmap;
  CUtensorMap wmap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, wp.data_ptr(), (int64_t)256 * 8192 * 2 / 64, 64, 2, 64, 64, promo);
  CUtensorMap omap = rtx_map(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, out.data_ptr(), m, 256, 4, 32, rbr, 0);
  long long* tlp = tl.numel() >= (int64_t)G * 8 ? (long long*)tl.data_ptr() : nullptr;
  auto st = at::cuda::getCurrentCUDAStream();
#define RTXHL(ntp, tp, kbc, xstg)                                                                                  \
  if (NTP == ntp && TP == tp && KBC == kbc && XSTG == xstg) {                                                       \
    using GG = rtx::GeoH<ntp, tp, kbc, xstg>;                                                                       \
    auto kf = rtx::kernh<ntp, tp, kbc, xstg>;                                                                       \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<G, 160, GG::SMEM, st>>>(xmap, wmap, omap, out.data_ptr<float>(), (unsigned*)tick.data_ptr(),               \
                                 (unsigned*)ready.data_ptr(), m, KS, xmapt, bt * 128, tlp, (int)ABL, opt);          \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "rtxh launch: ", cudaGetErrorString(e));                                          \
    return;                                                                                                         \
  }
  RTXH_LIST
  TORCH_CHECK(false, "rtxh: no instantiation for NTP=", NTP, " TP=", TP, " KBC=", KBC, " XSTG=", XSTG);
}
