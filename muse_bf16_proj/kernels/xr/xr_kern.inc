// xr: dense BF16 GEMM for m <= MT (= 128) tokens with x as the wgmma A operand straight from global memory (LDG into
// the A-fragment registers, no x tile in shared memory) and W as the B operand (TMA ring, 128B swizzle). Same CTA tile,
// cluster K split and push epilogue as dg; the difference is the shared-memory traffic per k-block: dg-RS moves the x
// tile through smem twice (TMA write + ldmatrix read, 2 x MT x 128 B) next to the W tile write and the wgmma B reads,
// which on the H200 binds its loop (~194 B/clk needed vs the 128 B/clk port); xr only has the W write + B reads.
// K order: within every 64-wide k-block the logical k index l = 16 s + r (s = k16 step, r = 0..15) holds physical
// column p(l) = 32 (s >> 1) + 8 c + 4 (s & 1) + q with c = (r & 7) >> 1, q = (r & 1) + 2 (r >> 3): thread (g, c) of a
// warp finds its A fragments of the 4 steps in two contiguous 16-byte pieces per row (W is stored in the same column
// order, so the products are the original ones). An A quad mixes two token rows, so the quads are assembled by moves.
// Consumers fence once per batch of B k-blocks (wgmma.fence waits for the pending x loads): the loads of batch i + 1
// fly while the wgmma of batch i run. Producer warpgroup: thread 0 issues the W ring; its registers are released to
// the consumers (setmaxnreg).
template <int MT, int NC, int CL, int STG>
struct XGeo {
  static constexpr int WT = NC * 128;          // W tile: NC rows x 64 k (bf16), 128B swizzle; multiple of 1024
  static constexpr int RING = STG * WT;
  static constexpr int TPR = MT / CL;          // tokens each cluster rank sums and writes
  static constexpr int CHUNK = TPR * NC * 4;   // one rank's slice of a partial, in fragment order
  static constexpr int RECV = (CL - 1) * CHUNK;
  static constexpr int BODY = RING + RECV;
  static constexpr int RECV0 = RING;
  static constexpr int SMEM = 1024 + BODY + (2 * STG + 1) * 8 + 64;
};

DEV uint32_t ldx1(const __nv_bfloat16* p) {
  uint32_t v;
  asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

template <int MT, int NC, int CL, int STG, int B>
__global__ void __launch_bounds__((MT / 64 + 1) * 128, 1)
kern(const __grid_constant__ CUtensorMap wmap, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
     int m, int N, int K, int KS, long long* dbg, int ntiles) {
#define XR_TS(k) if (dbg && threadIdx.x == 128) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); dbg[blockIdx.x * 8 + (k)] = t_; }
  XR_TS(0)
  constexpr int NCW = MT / 64;
  using GG = XGeo<MT, NC, CL, STG>;
  constexpr int TPR = GG::TPR, NCH = NC / 8;
  static_assert(STG >= 2 * B, "xr: the ring must hold two batches");
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
  const uint32_t sb = s2u(smem);
  uint64_t* full = (uint64_t*)(smem + GG::BODY);
  uint64_t* empty = full + STG;
  uint64_t* rbar = empty + STG;
  const int tid = threadIdx.x, wgi = tid >> 7;
  const int rank = blockIdx.x % CL, tile = (blockIdx.x / CL) % ntiles, t0 = (blockIdx.x / CL / ntiles) * MT;
  const int kb0 = rank * KS, n0 = tile * NC;
  auto issue = [&](int s) {
    const int slot = s % STG;
    const uint32_t bar = s2u(&full[slot]);
    mbar_expect_tx(bar, GG::WT);
    tma_2d(sb + slot * GG::WT, &wmap, (kb0 + s) * 64, n0, bar);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmap) : "memory");
    for (int i = 0; i < STG; i++) { mbar_init(s2u(&full[i]), 1); mbar_init(s2u(&empty[i]), NCW); }
    mbar_init(s2u(rbar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int s = 0; s < STG && s < KS; s++) issue(s);
    if (CL > 1) mbar_expect_tx(s2u(rbar), GG::RECV);
  }
  __syncthreads();
  if (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  float acc[NC / 2];
#pragma unroll
  for (int i = 0; i < NC / 2; i++) acc[i] = 0.f;
  const int w = (tid & 127) >> 5, l = tid & 31, cw = wgi - 1;
  if (wgi == 0) {
    // producer: refills the ring, then leaves (the epilogue is the consumers' alone, so no live accumulator ever has
    // to fit this warpgroup's 40 registers)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    if (tid == 0) {
      for (int s = STG; s < KS; s++) {
        mbar_wait(s2u(&empty[s % STG]), ((s / STG) - 1) & 1);
        issue(s);
      }
    }
    return;
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    // rows g and g + 8 of this warp's 16 tokens; thread column group c: physical k 8 c .. 8 c + 7 and 32 + 8 c ..
    const int g = l >> 2, c = l & 3;
    // rows past m read row m - 1 (no predication in front of the wgmma): they only feed output rows that are not stored
    const int ta = min(t0 + cw * 64 + w * 16 + g, m - 1), tb = min(t0 + cw * 64 + w * 16 + g + 8, m - 1);
    const unsigned int* xa = (const unsigned int*)(x + (size_t)ta * K + kb0 * 64);   // 32-bit words
    const unsigned int* xb = (const unsigned int*)(x + (size_t)tb * K + kb0 * 64);
    // A fragment of k16 step k (natural K order): {(g, 2c), (g + 8, 2c), (g, 2c + 8), (g + 8, 2c + 8)} pairs, loaded
    // straight into the four registers wgmma reads (32-bit loads; the r0 / r2 loads of a warp cover whole 32 B sectors)
    // x loads: 4 x 16 B per k-block (rows g / g + 8, physical k 8 c .. 8 c + 7 and 32 + 8 c ..; W uses the same xr
    // column order, see xr_pack), turned into the wgmma A quads by register moves right before the batch's fence
    uint4 tl[B][4];
    uint32_t qa[B][4][4], qb[B][4][4];
#define XR_LDB(bi_)                                                                                                    \
    _Pragma("unroll") for (int j = 0; j < B; j++) {                                                                    \
      const int off = ((bi_) * B + j) * 32 + 4 * c;                                                                    \
      tl[j][0] = __ldg((const uint4*)(xa + off)); tl[j][1] = __ldg((const uint4*)(xb + off));                          \
      tl[j][2] = __ldg((const uint4*)(xa + off + 16)); tl[j][3] = __ldg((const uint4*)(xb + off + 16));                \
    }
#define XR_BUILD(q)                                                                                                    \
    _Pragma("unroll") for (int j = 0; j < B; j++) {                                                                    \
      q[j][0][0] = tl[j][0].x; q[j][0][1] = tl[j][1].x; q[j][0][2] = tl[j][0].y; q[j][0][3] = tl[j][1].y;            \
      q[j][1][0] = tl[j][0].z; q[j][1][1] = tl[j][1].z; q[j][1][2] = tl[j][0].w; q[j][1][3] = tl[j][1].w;            \
      q[j][2][0] = tl[j][2].x; q[j][2][1] = tl[j][3].x; q[j][2][2] = tl[j][2].y; q[j][2][3] = tl[j][3].y;            \
      q[j][3][0] = tl[j][2].z; q[j][3][1] = tl[j][3].z; q[j][3][2] = tl[j][2].w; q[j][3][3] = tl[j][3].w;            \
    }
#define XR_MM(bf, bi_)                                                                                                 \
    {                                                                                                                  \
      uint64_t dsc[B];                                                                                                 \
      _Pragma("unroll") for (int j = 0; j < B; j++) {                                                                  \
        const int s = (bi_) * B + j;                                                                                   \
        dsc[j] = make_desc(sb + (s % STG) * GG::WT);                                                                   \
        mbar_wait(s2u(&full[s % STG]), (s / STG) & 1);                                                                 \
      }                                                                                                                \
      const int first = (bi_) == 0 ? 0 : 1;                                                                            \
      wg_fence();                                                                                                      \
      _Pragma("unroll") for (int j = 0; j < B; j++) {                                                                  \
        wgmma_rs<NC>(acc, bf[j][0], dsc[j], j == 0 ? first : 1);                                                       \
        wgmma_rs<NC>(acc, bf[j][1], dsc[j] + 2, 1);                                                                    \
        wgmma_rs<NC>(acc, bf[j][2], dsc[j] + 4, 1);                                                                    \
        wgmma_rs<NC>(acc, bf[j][3], dsc[j] + 6, 1);                                                                    \
      }                                                                                                                \
      wg_commit();                                                                                                     \
    }
#define XR_REL(bi_)                                                                                                    \
    if ((tid & 127) == 0) {                                                                                            \
      _Pragma("unroll") for (int j = 0; j < B; j++) mbar_arrive(s2u(&empty[((bi_) * B + j) % STG]));                   \
    }
    const int NB = KS / B;
    XR_LDB(0)
    for (int bi = 0; bi < NB; bi += 2) {
      XR_BUILD(qa)
      XR_MM(qa, bi)
      if (bi == 0) { XR_TS(1) }
      wg_wait<1>();
      if (bi > 0) { XR_REL(bi - 1) }
      XR_LDB(bi + 1)
      XR_BUILD(qb)
      XR_MM(qb, bi + 1)
      wg_wait<1>();
      XR_REL(bi)
      if (bi + 2 < NB) { XR_LDB(bi + 2) }
    }
#undef XR_BUILD
#undef XR_LDB
#undef XR_MM
#undef XR_REL
    wg_wait<0>();
    XR_TS(2)
  }
  // cluster K split: push epilogue (as dg PUSH)
  constexpr int FR = NCH * 32 * 16;
  const int tw = cw * 64 + w * 16;
  const int own = tw / TPR, wo = (tw - own * TPR) / 16;
  if (CL > 1) {
    if (wgi > 0) {
      asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
      if (own != rank) {
        const int slot = rank < own ? rank : rank - 1;
        uint32_t dst, bar;
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(sb + GG::RECV0 + (uint32_t)(slot * GG::CHUNK + wo * FR + l * 16)), "r"(own));
        asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(s2u(rbar)), "r"(own));
#pragma unroll
        for (int j = 0; j < NCH; j++)
          asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
                       :: "r"(dst + j * 512), "f"(acc[4 * j]), "f"(acc[4 * j + 1]), "f"(acc[4 * j + 2]), "f"(acc[4 * j + 3]), "r"(bar) : "memory");
      } else {
        mbar_wait(s2u(rbar), 0);
#pragma unroll
        for (int q = 0; q < CL - 1; q++) {
          const uint32_t rp = sb + GG::RECV0 + (uint32_t)(q * GG::CHUNK + wo * FR + l * 16);
#pragma unroll
          for (int j = 0; j < NCH; j++) {
            float4 v;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(rp + j * 512));
            acc[4 * j] += v.x; acc[4 * j + 1] += v.y; acc[4 * j + 2] += v.z; acc[4 * j + 3] += v.w;
          }
        }
      }
    }
  }
  if (wgi > 0 && own == rank) {
    const int t = t0 + tw + (l >> 2);
#pragma unroll
    for (int j = 0; j < NCH; j++) {
      const int n = n0 + 8 * j + 2 * (l & 3);
      if (n < N) {
        __nv_bfloat162 h0 = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]), h1 = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
        if (t < m) *(__nv_bfloat162*)(out + (size_t)t * N + n) = h0;
        if (t + 8 < m) *(__nv_bfloat162*)(out + (size_t)(t + 8) * N + n) = h1;
      }
    }
  }
  XR_TS(4)
}
