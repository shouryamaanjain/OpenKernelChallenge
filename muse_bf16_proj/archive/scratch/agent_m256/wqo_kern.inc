// ---- wqo kernel (appended after the shared helpers + wgmma128 by build_wqo.py) ----
// x tile: 128 tokens x 64 k BF16 (16 KB); W unit per k-block: 4 strips of 16 rows (64 rows, 6 KB)
constexpr int NCW = 8, WB = 4 * 1536, XT = 128 * 128;

struct Params {
  const uint8_t* w;              // stream order [KB][RT][WB] (wqo_host.wqo_stream)
  const uint32_t* esc;           // wqo_host.plan_wqo: [RT * 2 warpgroups * 4 warps][44]
  long long* dbg;                // timelines [G][32] (optional)
  int m, N, KB, RT;
  uint32_t base4, xtb;
};

template <int WS, int XS>
struct Geo {
  static constexpr int XR = XS * XT, WR = WS * WB;
  static constexpr int RECS = NCW * 176;
  static constexpr int OFF_W = XR, OFF_REC = XR + WR, OFF_BAR = OFF_REC + RECS;
  static constexpr int NBAR = 2 * XS + 2 * WS + 1;
  static constexpr int SMEM = 1024 + OFF_BAR + NBAR * 8;
  static_assert(XS % 2 == 0 && WS % 2 == 0, "each warpgroup owns every other ring slot");
  static_assert(XR >= 2 * 16384 + 2 * 8192, "epilogue exchange (32 KB) + output tiles (16 KB) in the x ring");
  static_assert(OFF_W % 1024 == 0 && SMEM <= 232448, "shared memory");
};

constexpr int THREADS = 384, RCONS = 240;

// CTA = 64 weight rows x all (<= 128) tokens x the whole K; consumer warpgroup h takes k-blocks j = h, h + 2, .. (its
// own half of the x / W rings), accumulates a 64 x 128 FP32 partial; at the end the two partials meet in shared memory
// (warpgroup h owns token half h: one FP32 add per element) and each warpgroup TMA-stores a BF16 [64 tokens][64 rows]
// tile. No cross-CTA communication.
template <int WS, int XS, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap) {
  using GG = Geo<WS, XS>;
  constexpr bool NOW = ABL & 32;
  constexpr int DBGW = 32;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  const uint32_t xring = sb, wring = sb + GG::OFF_W, recs = sb + GG::OFF_REC;
  uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
  uint64_t* xempty = xfull + XS;
  uint64_t* wfull = xempty + XS;
  uint64_t* wempty = wfull + WS;
  uint64_t* recbar = wempty + WS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x, KB = p.KB;
#define WQO_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[rt * DBGW + (k)] = t_; }
  if (tid == 0) {
    WQO_TS(0)
    if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[rt * DBGW + 5] = sm_; }
  }
  const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
  const size_t wstride = (size_t)p.RT * WB;
  const uint8_t* wsrc = p.w + (size_t)rt * WB;
  uint64_t pol = 0;
  auto wload = [&](const int c) {
    const int slot = c % WS;
    mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB);
    if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB, wsrc + (size_t)c * wstride, WB, s2u(&wfull[slot]), pol);
  };
  auto xload = [&](const int c) {
    const int slot = c % XS;
    const uint32_t bar = s2u(&xfull[slot]);
    if (ABL & 2) { mbar_arrive(bar); return; }
    mbar_expect_tx(bar, p.xtb);
    tma_2d(xring + slot * XT, &xmap, c * 64, 0, bar);
  };
  if (wprod) {
    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), 4); }
    mbar_init(s2u(recbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    mbar_expect_tx(s2u(recbar), GG::RECS);
    bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)rt * NCW * 44), GG::RECS, s2u(recbar));
    if (!NOW) for (int c = 0; c < WS && c < KB; c++) wload(c);
  }
  if (xprod) {
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    if (!NOW) for (int c = 0; c < XS && c < KB; c++) xload(c);
  }
  __syncthreads();
  if (warp >= NCW) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
    if (!NOW) {
      if (wprod) {
        for (int c = WS; c < KB; c++) {
          mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
          wload(c);
        }
      } else if (xprod) {
        for (int c = XS; c < KB; c++) {
          mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
          xload(c);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
  const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
  const int KBh = (KB - h + 1) / 2;   // this warpgroup's k-blocks: h, h + 2, ..
  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; i++) acc[i] = 0.f;
  const uint32_t wrecs = recs + warp * 176;
  uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;
  uint32_t A0[16], A1[16];
  uint4 wq2[2][3];
  const uint32_t b4 = p.base4;
  const uint32_t wlane = wring + w4 * 1536 + lane * 16;
  // ring position of this warpgroup's i-th k-block: slot (h + 2 i) % N, parity flips every N / 2 of its k-blocks
  struct Ring { uint32_t s, ph; };
  auto adv2 = [](Ring& r, const uint32_t n) { r.s += 2; if (r.s >= n) { r.s -= n; r.ph ^= 1u; } };
  auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int i) {
    if constexpr (ABL & 4) { w[0] = make_uint4(i, lane, 3, 4); w[1] = make_uint4(5, i, 7, 8); w[2] = make_uint4(9, 10, i, 12); }
    else { const uint32_t ua = wlane + slot * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
  };
  auto decw = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
    for (int s_ = 0; s_ < 4; s_++) {
      const uint32_t lg = s_ == 0 ? w[0].x : s_ == 1 ? w[0].y : s_ == 2 ? w[0].z : w[0].w;
      const uint32_t lg8 = s_ == 0 ? w[1].x : s_ == 1 ? w[1].y : s_ == 2 ? w[1].z : w[1].w;
      const uint32_t cw = s_ == 0 ? w[2].x : s_ == 1 ? w[2].y : s_ == 2 ? w[2].z : w[2].w;
      HG2(cw, b4, hg, hg8)
      Ab[4 * s_ + 0] = prmt(lg, hg, 0x5140);
      Ab[4 * s_ + 1] = prmt(lg8, hg8, 0x5140);
      Ab[4 * s_ + 2] = prmt(lg, hg, 0x7362);
      Ab[4 * s_ + 3] = prmt(lg8, hg8, 0x7362);
    }
  };
  // escape records of this warp (strip w4, k-blocks j = h + 2 n: local index n)
  auto patch = [&](const int n, uint32_t (&Ab)[16]) {
    if constexpr (!(ABL & 256)) {
      const uint32_t em = n < 32 ? (em0 >> n) : (em1 >> (n - 32));
      if ((em & 1u) && (myrec & 0xFFu) == (uint32_t)n) {
        uint32_t more;
        do {
          const int e = (myrec >> 13) & 31;
          const uint32_t hb = (myrec >> 18) & 0xFFu;
          const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
          const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
          for (int r = 0; r < 16; r++)
            if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
          more = (myrec >> 8) & 1u;
          const uint32_t nx = myrec >> 26;
          myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
        } while (more);
      }
    }
  };
  constexpr bool EP = !(ABL & 2048) && !NOW;
  Ring xc = {(uint32_t)h, 0}, xr = {(uint32_t)h, 0}, wrl = {(uint32_t)h, 0}, wl = {(uint32_t)h, 0};
  uint32_t xok = 0, wok = 0;
  // step i (this warpgroup's i-th k-block; sp = i & 1, a literal at the call sites): group i on Ac, LDS of k-block
  // i + 2 right after the commit, wait for group i - 1, decode k-block i + 1 into An, patch, release its W slot
  auto step = [&](const int i, uint32_t (&Ac)[16], uint32_t (&An)[16], const int sp) {
    if (!NOW && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
    if (i + 2 < KBh && !NOW && !wok) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    wg_fence();
    if constexpr (EP) {
      Ring x = xc, w = wl;
      adv2(x, XS); adv2(w, WS);
      xok = mbar_test(s2u(&xfull[x.s]), x.ph);
      wok = mbar_test(s2u(&wfull[w.s]), w.ph);
    }
    {
      const uint64_t d0 = make_desc(xring + xc.s * XT);
      if constexpr (ABL & 1) {
        asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
        asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
      } else {
        wgmma128(acc, Ac + 0, d0 + 0); wgmma128(acc, Ac + 4, d0 + 2); wgmma128(acc, Ac + 8, d0 + 4); wgmma128(acc, Ac + 12, d0 + 6);
      }
    }
    wg_commit();
    lds_into(wq2[sp], wl.s, i + 2);
    adv2(wl, WS);
    wg_wait<1>();
    adv2(xc, XS);
    if (i > 0) {
      if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
      adv2(xr, XS);
    }
    decw(An, wq2[1 - sp]);
    if (i + 1 < KBh) {
      patch(i + 1, An);
      if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
      adv2(wrl, WS);
    }
  };
  if (KBh > 0) {
    if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
    lds_into(wq2[0], wl.s, 0);
    adv2(wl, WS);
    mbar_wait(s2u(recbar), 0);
    const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
    myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
    em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
    decw(A0, wq2[0]);
    patch(0, A0);
    if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
    adv2(wrl, WS);
    if (KBh > 1) {
      if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
      lds_into(wq2[1], wl.s, 1);
      adv2(wl, WS);
    }
  }
  if (tid == 0) WQO_TS(1)
  const int KBe = KBh & ~1;
#pragma unroll 1
  for (int i0 = 0; i0 < KBe; i0 += 2) {
    step(i0, A0, A1, 0);
    step(i0 + 1, A1, A0, 1);
  }
  if (KBh & 1) step(KBe, A0, A1, 0);
  wg_wait<0>();
#pragma unroll
  for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
  if (tid == 0) WQO_TS(2)
  if (tid == 128) WQO_TS(7)
  // ---------------- epilogue: token-half exchange between the warpgroups (x ring, after both loops), BF16 store ----
  // acc[32 g + 4 k + e]: n-block 4 g + k... (acc[0..31] = tokens 0..63, acc[32..63] = tokens 64..127)
  asm volatile("bar.sync 1, 256;" ::: "memory");   // both warpgroups are done with the x ring
  const uint32_t xbuf = xring;                       // [dest warpgroup][8 chunks][128 threads][16 B]
  {
    const uint32_t dst = xbuf + (uint32_t)((h ^ 1) * 16384 + t * 16);
    if (h == 0) {
#pragma unroll
      for (int k = 0; k < 8; k++)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dst + k * 2048), "f"(acc[32 + 4 * k]), "f"(acc[33 + 4 * k]), "f"(acc[34 + 4 * k]), "f"(acc[35 + 4 * k]) : "memory");
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++)
        asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(dst + k * 2048), "f"(acc[4 * k]), "f"(acc[1 + 4 * k]), "f"(acc[2 + 4 * k]), "f"(acc[3 + 4 * k]) : "memory");
    }
  }
  asm volatile("bar.sync 1, 256;" ::: "memory");
  {
    const uint32_t src = xbuf + (uint32_t)(h * 16384 + t * 16);
    if (h == 0) {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float4 r; asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "r"(src + k * 2048));
        acc[4 * k] += r.x; acc[1 + 4 * k] += r.y; acc[2 + 4 * k] += r.z; acc[3 + 4 * k] += r.w;
      }
    } else {
#pragma unroll
      for (int k = 0; k < 8; k++) {
        float4 r; asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "r"(src + k * 2048));
        acc[32 + 4 * k] += r.x; acc[33 + 4 * k] += r.y; acc[34 + 4 * k] += r.z; acc[35 + 4 * k] += r.w;
      }
    }
  }
  // BF16 [64 tokens][64 rows] tile of token half h (stmatrix.x4.trans; lane l addresses stored row r_ (token 8 (2k +
  // (q >> 1)) + r_) of matrix q (rows 16 w4 + 8 (q & 1) ..)), x ring past the exchange buffers
  const uint32_t tile = xring + 32768u + (uint32_t)(h * 8192);
  {
    const int q = lane >> 3, r_ = lane & 7;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float* v = acc + 32 * h + 8 * k;
      const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
      const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
      const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
      const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
                      "r"(*(const uint32_t*)&m3) : "memory");
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("bar.sync %0, 128;" :: "r"(2 + h) : "memory");
  if (t == 0) {
    if (64 * h < p.m)
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(rt * 64), "r"(64 * h), "r"(tile) : "memory");
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
  }
  if (tid == 0) WQO_TS(6)
}
}  // namespace wqo

#ifndef WQO_LIST   // (WS, XS, ABL)
#define WQO_LIST(X) X(8, 8, 0)
#endif

static PFN_cuTensorMapEncodeTiled_v12000 wqo_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

// w: wqo_stream(..) uint8 [KB][N / 64][6144]; x [m, K] bf16 (m <= 128); out [m, N] bf16; esc: plan_wqo(..)
void wqo_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 128, "wqo: m <= 128");
  TORCH_CHECK(N % 64 == 0 && K == KB * 64 && KB >= 4, "wqo: shape");
  const int RT = N / 64;
  wqo::Params p;
  p.w = (const uint8_t*)w.data_ptr();
  p.esc = (const uint32_t*)esc.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap, omap;
  {
    cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)K * 2};
    const int rb = m < 128 ? ((m + 7) & ~7) : 128;   // stale rows past m feed only unstored tokens
    p.xtb = (uint32_t)rb * 128u;
    cuuint32_t box[2] = {64, (cuuint32_t)rb};
    cuuint32_t estr[2] = {1, 1};
    CUresult rr = wqo_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "wqo: x tensor map failed ", (int)rr);
  }
  {
    cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
    cuuint64_t strides[1] = {(cuuint64_t)N * 2};
    cuuint32_t box[2] = {64, 64};
    cuuint32_t estr[2] = {1, 1};
    CUresult rr = wqo_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rr == CUDA_SUCCESS, "wqo: out tensor map failed ", (int)rr);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define WQOL(ws, xs, ab)                                                                                               \
  if (WS == ws && XS == xs && abl == ab) {                                                                            \
    using GG = wqo::Geo<ws, xs>;                                                                                      \
    auto kf = wqo::kern<ws, xs, ab>;                                                                                  \
    static bool init = false;                                                                                         \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
    kf<<<RT, wqo::THREADS, GG::SMEM, st>>>(xmap, p, omap);                                                            \
    cudaError_t e = cudaGetLastError();                                                                               \
    TORCH_CHECK(e == cudaSuccess, "wqo launch failed: ", cudaGetErrorString(e));                                      \
    return;                                                                                                           \
  }
  WQO_LIST(WQOL)
  TORCH_CHECK(false, "wqo: no instantiation WS=", WS, " XS=", XS, " abl=", abl);
}
