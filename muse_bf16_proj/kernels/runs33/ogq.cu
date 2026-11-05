
// ogq (scratch/runs33/ogq.cu): og (WP = 1, MW = NWG = KQ = CL = 1) with the CTA's 64-row W slice resident in shared
// memory (all KB prepacked 8 KB tiles requested at t = 0, one barrier each) and the NT tokens processed in NQ sequential
// passes of TQ = NT / NQ tokens: pass p streams its x tiles through an XS-stage ring and runs m64nTQk16 per k16 step,
// then stores its [TQ][64] bf16 tile with one async TMA store from one of two staging buffers. Only the last pass's
// store stays on the critical path (og pays the whole 2 / 4 MB end-of-kernel output burst at the ~4.5 TB/s L2 write
// rate: H100 o m=256 7.7 us vs 6.7 without the store, m=128 6.5 vs 6.1).
namespace og {
template <int NT, int NQ, int XS, int KB>
struct GeoQ {
  static constexpr int TQ = NT / NQ;
  static constexpr int WR = KB * 8192;               // resident W: KB tiles of 64 rows x 64 k (prepacked, swizzled)
  static constexpr int XT = TQ * 128;                // x tile of one pass: TQ tokens x 64 k
  static constexpr int OUT = TQ * 128;               // one bf16 staging tile [TQ][64] (128B swizzle)
  static constexpr int SMEM = 1024 + WR + XS * XT + 2 * OUT + (KB + 2 * XS) * 8 + 64;
  static_assert(TQ % 16 == 0 && TQ <= 256 && XS <= KB, "ogq: TQ / XS");
  static_assert(SMEM <= 232448, "ogq: shared memory");
};

template <int NT, int NQ, int XS, int KB>
__global__ void __launch_bounds__(160, 1)
kernq(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap, const __nv_bfloat16* __restrict__ wpk,
      int xbytes, int np) {
  using GG = GeoQ<NT, NQ, XS, KB>;
  constexpr int TQ = GG::TQ;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem), xr = sb + GG::WR;
  uint64_t* wfull = (uint64_t*)(smem + GG::WR + XS * GG::XT + 2 * GG::OUT);
  uint64_t* xfull = wfull + KB;
  uint64_t* xempty = xfull + XS;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int cta = blockIdx.x, r0 = cta * 64;
  const int NX = np * KB;   // x tiles of the passes that hold tokens (pass-major: j = p KB + s)
  if (warp == 4 && lane == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
    for (int s = 0; s < KB; s++) mbar_init(s2u(&wfull[s]), 1);
    for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (int s = 0; s < KB; s++) {   // the whole W slice at t = 0, pass 0's first x tiles interleaved
      mbar_expect_tx(s2u(&wfull[s]), 8192);
      bulk_g2s_h(sb + s * 8192, wpk + ((size_t)cta * KB + s) * 4096, 8192, s2u(&wfull[s]), pol);
      if (s < XS && s < NX) {
        mbar_expect_tx(s2u(&xfull[s]), xbytes);
        tma_2d(xr + s * GG::XT, &xmap, s * 64, 0, s2u(&xfull[s]));
      }
    }
  }
  __syncthreads();
  if (warp == 4) {
    if (lane == 0) {
      for (int j = XS; j < NX; j++) {
        const int slot = j % XS, p = j / KB, s = j % KB;
        mbar_wait(s2u(&xempty[slot]), ((j / XS) - 1) & 1);
        mbar_expect_tx(s2u(&xfull[slot]), xbytes);
        tma_2d(xr + slot * GG::XT, &xmap, s * 64, p * TQ, s2u(&xfull[slot]));
      }
    }
    return;
  }
  const int ltid = tid & 127, w4 = warp & 3;
  const int mi = lane >> 3, rh = mi & 1, tb = mi >> 1, i8 = lane & 7;
  float acc[TQ / 2];
#pragma unroll 1
  for (int p = 0; p < np; p++) {
#pragma unroll
    for (int i = 0; i < TQ / 2; i++) acc[i] = 0.f;
#pragma unroll 1
    for (int s = 0; s < KB; s++) {
      const int j = p * KB + s, slot = j % XS;
      if (p == 0) mbar_wait(s2u(&wfull[s]), 0);
      mbar_wait(s2u(&xfull[slot]), (j / XS) & 1);
      wg_fence();
#pragma unroll
      for (int k = 0; k < 4; k++) wgmma_ss<TQ>(acc, make_desc(sb + s * 8192 + k * 32), make_desc(xr + slot * GG::XT + k * 32), 1);
      wg_commit();
      wg_wait<1>();
      if (j > 0 && ltid == 0) mbar_arrive(s2u(&xempty[(j - 1) % XS]));   // group j - 1 retired: its x slot may refill
    }
    wg_wait<0>();
#pragma unroll
    for (int i = 0; i < TQ / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
    // staging buffer p & 1: the store of pass p - 2 must have read it (thread 0 issued it; one more group may run)
    if (p >= 2 && tid == 0) asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
    asm volatile("bar.sync 2, 128;" ::: "memory");
    unsigned char* ot = smem + GG::WR + XS * GG::XT + (p & 1) * GG::OUT;
#pragma unroll
    for (int j = 0; j < TQ / 8; j += 2) {
      uint32_t p0, p1, p2, p3;
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j + 0]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(p3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
      const int t = 8 * (j + tb) + i8;
      const uint32_t addr = s2u(ot) + t * 128 + (((2 * w4 + rh) ^ (t & 7)) << 4);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                   :: "r"(addr), "r"(p0), "r"(p1), "r"(p2), "r"(p3) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync 2, 128;" ::: "memory");
    if (tid == 0) {
      asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
                   :: "l"((uint64_t)&omap), "r"(r0), "r"(p * TQ), "r"(s2u(ot)) : "memory");
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
    }
  }
  if (tid == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
}
}  // namespace og

// w: prepacked [N / 64][16][64 x 64 swizzled] (pack_w_og); x: BF16 [m, 1024]; out: BF16 [m, N]; m <= NT
void ogq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NQ, int64_t XS) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(N % 64 == 0 && K == 1024 && m <= NT && NT % NQ == 0, "ogq: shape");
  const int TQ = (int)(NT / NQ), np = (m + TQ - 1) / TQ;
  CUtensorMap xmap = og_map(x.data_ptr(), m, K, 64, TQ, true);
  CUtensorMap omap = og_map(out.data_ptr(), m, N, 64, TQ, true);
  auto st = at::cuda::getCurrentCUDAStream();
#define OGQL(nt, nq, xs)                                                                                            \
  if (NT == nt && NQ == nq && XS == xs) {                                                                           \
    using GG = og::GeoQ<nt, nq, xs, 16>;                                                                            \
    auto kf = og::kernq<nt, nq, xs, 16>;                                                                            \
    static bool init = false;                                                                                       \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }   \
    kf<<<N / 64, 160, GG::SMEM, st>>>(xmap, omap, (const __nv_bfloat16*)w.data_ptr(), TQ * 128, np);              \
    cudaError_t e = cudaGetLastError();                                                                             \
    TORCH_CHECK(e == cudaSuccess, "ogq launch: ", cudaGetErrorString(e));                                           \
    return;                                                                                                         \
  }
  OGQL(256, 4, 8) OGQL(256, 2, 4) OGQL(128, 2, 8) OGQL(128, 4, 8)
  TORCH_CHECK(false, "ogq: no instantiation NT=", NT, " NQ=", NQ, " XS=", XS);
}
