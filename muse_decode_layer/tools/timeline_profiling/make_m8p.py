"""moe8 with the pooler phase fused in front (pmode, T = 1): dev/moe8_src_pre_pf.py (v184/v192's moe8) ->
dev/moe8_src_p.py.

pmode: the pooler + router GEMV (wgemmc's 12-bit tiles, 128 rows x 64 k, router row blocks first in every CTA's
tile list) runs through moe8's own TMA ring (2 tiles + their h chunks per stage; consumer warp w decodes rows
16 (w & 7).. of tile w >> 3 and runs mma.sync with B from the stage's h chunk); partial sums go to fp32 accumulators
(red.add; two parities by call generation: the kernel zeroes the other parity's). The reducer warp applies the
escapes, counts the CTAs whose router partials are in (grid counter R), then routes token 0 (moeprep's warp code)
and builds the unit tables while the consumers are still on pooler tiles; the producer streams the first MoE
stages right after the pooler tiles. One grid barrier (pooler partials in) before the consumers' token-row loads
(bf16(p * gain), the RMS factor on the W13 sums: the FUSE2 path). Replaces wgemmc(pooler) + moeprep + moe8's
start-up. python make_m8p.py"""
import re

D = "/home/ubuntu/okc-work/muse_decode_layer/dev/"
s = open(D + "moe8_src_pre_pf.py").read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:200])
    s = s.replace(old, new)


def cut(a, b, start=0):
    """text from anchor a (inclusive) to anchor b (exclusive)"""
    i = s.index(a, start)
    j = s.index(b, i)
    return s[i:j]


# ---------------- extract the code to reuse (before patching) ----------------
# token 0's routing (fused v2, warp 0) and the T <= 8 tables (warp 0)
route_code = cut("      float bi[8], sc[8];\n", "    } else if (warp <= 8) {   // warps 1..8: the pooler row")
tab_code = cut("    const int npairs = p.T * TOPK;\n    int v0 = lane < npairs ?", "  } else if (warp == 0) {   // up to 32 tokens")
ssp_code = cut("      const int i0 = (tid - 32) * 16;\n", "    }\n    // fused v2: the token row enters")
route_code = route_code.replace("__ldcg(p.lg + k * 32 + lane)", "__ldcg(lga + k * 32 + lane)")
route_code = route_code.replace("bi[k] = __ldg(p.rbias + k * 32 + lane);", "bi[k] = rb_pre[k];")
route_code = route_code.replace("      uint32_t k0, k1, k2, k3, k4, k5, k6, k7;\n", "      M8TR(38);\n      uint32_t k0, k1, k2, k3, k4, k5, k6, k7;\n", 1)
assert "rb_pre" in route_code
assert "p.lg" not in route_code
tab_code = tab_code.replace("g1pre", "gs1v").replace("g2pre", "gs2v")
ssp_code = ssp_code.replace("p.pp + i0", "ppa + i0")
assert "p.pp" not in ssp_code

# ---------------- trace: M8TR (lane 0 of the calling warp; the reducer's stamps) ----------------
rep("""#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)""",
    """#define M8T(slot) do { if ((threadIdx.x & 255) == 0 && (slot) < 64) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)
#define M8TR(slot) do { if ((threadIdx.x & 31) == 0) g_m8tr[blockIdx.x * 64 + (slot)] = gtime(); } while (0)""")
rep("""#define M8T(slot) do {} while (0)
#define M8F(kk, slot) do {} while (0)""", """#define M8T(slot) do {} while (0)
#define M8TR(slot) do {} while (0)
#define M8F(kk, slot) do {} while (0)""")

# ---------------- Params ----------------
rep("""  int dynpct;
  int* pool;
};""", """  int dynpct;
  int* pool;
  // pmode (T = 1): the pooler + router GEMV runs in this kernel first (12-bit tiles, router row blocks first)
  int pmode;
  int pnearly;               // MoE stages issued before the consumers' token-row loads (they queue behind TMA bytes)
  const uint8_t* pwt;        // pr_c tiles [36 row blocks x 128 k-chunks][CT_GSTRIDE]: pooler rows 0..4095, router hi / lo
  const int* pesc_off;       // [4609] escapes per tile (prefix)
  const int4* pesc;          // escapes: row, k, w bits, stand-in bits
  const __nv_bfloat16* ph;   // h [T, 8192]: the pooler's input
  float* ppbuf;              // [2][T * 4096] pooler output accumulators, zero at rest (parity = call generation & 1)
  float* lgbuf;              // [2][T * 256] logits accumulators (hi + lo rows), zero at rest
  unsigned* pbar;            // [4]: router counter / generation, pooler counter / generation
};""")

# ---------------- constants, barrier index, helpers ----------------
rep("constexpr int XCH = 2 * NSLOT, FRE = XCH + NXB, PKB = FRE + NXB, PKF = PKB + NPK * NPKB, IFR = PKF + NPK;   // barrier indices",
    "constexpr int XCH = 2 * NSLOT, FRE = XCH + NXB, PKB = FRE + NXB, PKF = PKB + NPK * NPKB, IFR = PKF + NPK;   // barrier indices\n"
    "constexpr int RDN = IFR + NXB;   // pmode: every consumer warp's router partials are out\n"
    "constexpr int ESB = RDN + 1;     // pmode: this CTA's escape list landed (partials area + ESO)")
rep("constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1);", "constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 2;")
rep("""  int ns;                   // this cluster's static units (S.ul[0 .. ns)); later entries are claimed (dynamic tail)""",
    """  int ns;                   // this cluster's static units (S.ul[0 .. ns)); later entries are claimed (dynamic tail)
  unsigned pgen[2];         // pmode: router / pooler barrier generations at entry
  int erng[4];              // pmode: this CTA's escape ranges (router tiles, pooler tiles)
  short es[40], ee[40];     // pmode: each tile's escapes in the shared-memory list [es, ee)""")
rep("""__device__ __forceinline__ uint32_t sel4(const uint4& v, int i)""", """// pmode: wgemmc's 12-bit tiles (layout: see _ct_compress in the layer)
constexpr int CT_DATA = 12288, CT_BYTES = CT_DATA + 128, CT_SLOT = 13312, CT_GSTRIDE = 13312;
constexpr int PKC = 128, PRB = 32, PRR = 4;   // k-chunks per row (8192 / 64); pooler / router row blocks
constexpr int PTS = 3;                        // pooler-phase stage: 3 tiles' 12288 data bytes (= STAGE exactly)
constexpr int PHB = 4096;                     // per slot in the partials area: 3 x 16 B tile headers, then h chunks (1 KB each)
static_assert(PTS * CT_DATA == STAGE, "pooler-phase stage");
__device__ __forceinline__ uint32_t prmt32(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
// warp w's 16 rows of a 12-bit tile -> the mma A fragments of its 4 k-steps (bf16, exact except the escapes' stand-ins)
__device__ __forceinline__ void ct_decode(const unsigned char* tile, uint32_t base, int w, int lane, uint32_t (&A)[4][4]) {
  const uint4 c0 = *(const uint4*)(tile + (w * 3 + 0) * 512 + lane * 16);
  const uint4 c1 = *(const uint4*)(tile + (w * 3 + 1) * 512 + lane * 16);
  const uint4 cw = *(const uint4*)(tile + (w * 3 + 2) * 512 + lane * 16);
  const uint32_t b4 = base * 0x01010101u;
  const uint32_t lw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
  const uint32_t cs[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
  for (int s = 0; s < 4; s++) {
    const uint32_t C = cs[s];
    const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
    const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
    A[s][0] = prmt32(lw[2 * s], h0, 0x5140); A[s][1] = prmt32(lw[2 * s], h0, 0x7362);
    A[s][2] = prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = prmt32(lw[2 * s + 1], h1, 0x7362);
  }
}
constexpr int ESO = 16384, EMAX = 1024;      // pmode escape list in the partials area: up to 1024 x 16 B
__device__ __forceinline__ unsigned ld_rlx_u32(const unsigned* a) {
  unsigned v; asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ unsigned ld_acq_u32(const unsigned* a) {
  unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i)""")

# ---------------- kernel entry: pmode setup, barrier, pre-wait weight tiles ----------------
rep("""    for (int i = 0; i < NPK; i++) mbar_init(bars_s + (PKF + i) * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");""",
    """    for (int i = 0; i < NPK; i++) mbar_init(bars_s + (PKF + i) * 8, 1);
    mbar_init(bars_s + RDN * 8, NCW);
    mbar_init(bars_s + ESB * 8, 2);   // the producer's expect_tx arrive + the reducer's (per-tile ranges)
    if (p.pmode) {   // generations at entry (stable until this call's barriers complete) and our escape ranges
      const int G0 = (int)gridDim.x, b0 = (int)blockIdx.x;
      S.pgen[0] = ld_rlx_u32(p.pbar + 1);
      S.pgen[1] = ld_rlx_u32(p.pbar + 3);
      S.erng[0] = p.pesc_off[PRB * PKC + PRR * PKC * b0 / G0];
      S.erng[1] = p.pesc_off[PRB * PKC + PRR * PKC * (b0 + 1) / G0];
      S.erng[2] = p.pesc_off[PRB * PKC * b0 / G0];
      S.erng[3] = p.pesc_off[PRB * PKC * (b0 + 1) / G0];
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");""")
rep("""  const float g1pre = warp == 0 ? __ldg(p.gs1 + lane) : 0.f, g2pre = warp == 0 ? __ldg(p.gs2 + lane) : 0.f;
  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel""",
    """  const float g1pre = warp == 0 ? __ldg(p.gs1 + lane) : 0.f, g2pre = warp == 0 ? __ldg(p.gs2 + lane) : 0.f;
  // ---- pmode: this CTA's pooler tiles (router row blocks first), call parity, the first stages before the PDL wait
  const int pm = p.pmode;
  const int G_ = (int)gridDim.x, b_ = (int)blockIdx.x;
  const int pr0 = PRR * PKC * b_ / G_, pr1 = PRR * PKC * (b_ + 1) / G_;   // router tiles [pr0, pr1) of 512
  const int pp0 = PRB * PKC * b_ / G_, pp1 = PRB * PKC * (b_ + 1) / G_;   // pooler tiles [pp0, pp1) of 4096
  const int nr = pm ? pr1 - pr0 : 0, ntl = pm ? nr + (pp1 - pp0) : 0, npst = (ntl + PTS - 1) / PTS;
  const int npre = npst < NSLOT ? npst : NSLOT;
  auto pm_tile = [&](int ti) -> int { return ti < nr ? PRB * PKC + pr0 + ti : pp0 + (ti - nr); };
  unsigned gR0 = 0, gB0 = 0;
  const float* ppa = p.pp;
  float* ppw = nullptr;
  float* lga = nullptr;
  uint64_t polf = 0, polk = 0;
  auto pm_issue_w = [&](int i) {   // stage i's tiles (data + header); the expected bytes include the h chunks (after the wait)
    const int slot = i % NSLOT;
    const uint32_t fb = bars_s + slot * 8;
    const int nv = min(PTS, ntl - PTS * i);
    mbar_expect_tx(fb, nv * (CT_DATA + 16 + p.T * 128));
    for (int hh = 0; hh < nv; hh++) {
      const uint8_t* src = p.pwt + (size_t)pm_tile(PTS * i + hh) * CT_GSTRIDE;
      tma_load_ef(ring_s + slot * STAGE + hh * CT_DATA, src, CT_DATA, fb, polf);
      tma_load_ef(smem_u32(smem + PART_OFF + slot * PHB + hh * 16), src + CT_DATA, 16, fb, polf);
    }
  };
  int nesc = 0;   // pmode: escapes in the shared-memory list (router tiles' first)
  float rb_pre[8], gs1_pre = 0.f, gs2_pre = 0.f;   // pmode reducer: router bias and global scales (static)
  int eo_r = 0, eo_p0 = 0, eo_p1 = 0;   // pmode reducer: esc_off at its tiles' boundaries (lane-indexed)
  if (pm && warp == W_RED) {   // before the TMA burst (loads queue behind in-flight TMA bytes)
    if (lane <= nr) eo_r = p.pesc_off[PRB * PKC + pr0 + lane];
    const int np_ = ntl - nr;
    if (lane <= np_) eo_p0 = p.pesc_off[pp0 + lane];
    if (lane + 32 <= np_) eo_p1 = p.pesc_off[pp0 + lane + 32];
  }
  if (pm) {
    __syncthreads();   // barrier inits, generations and escape ranges
    gR0 = S.pgen[0];
    gB0 = S.pgen[1];
    ppw = p.ppbuf + (size_t)(gB0 & 1) * (p.T * 4096);
    ppa = ppw;
    lga = p.lgbuf + (size_t)(gB0 & 1) * (p.T * 256);
    {
      const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
      const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr);
      nesc = cr + cp;
      if (warp == W_PROD && lane == 0) {
        polf = l2_evict_first();
        polk = l2_evict_normal();
        const uint32_t eb = bars_s + ESB * 8;
        mbar_expect_tx(eb, nesc * 16);
        if (cr) tma_load_ef(smem_u32(smem + PART_OFF + ESO), p.pesc + S.erng[0], cr * 16, eb, polk);
        if (cp) tma_load_ef(smem_u32(smem + PART_OFF + ESO + cr * 16), p.pesc + S.erng[2], cp * 16, eb, polk);
        for (int i = 0; i < npre; i++) pm_issue_w(i);
      }
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");   // (inits visible cluster-wide; waits are later)
    if (warp == W_RED) {   // per-tile ranges of the escape list, then the static loads
      const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
      const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr), np_ = ntl - nr;
      const int r0v = S.erng[0], p0v = S.erng[2];
      for (int it = 0; it < 2; it++) {   // (uniform trip count: the shuffles need every lane)
        const int ti = lane + 32 * it;
        const int rA = __shfl_sync(0xffffffffu, eo_r, min(ti, 31)), rB = __shfl_sync(0xffffffffu, eo_r, min(ti + 1, 31));
        const int j = max(ti - nr, 0);
        const int pA0 = __shfl_sync(0xffffffffu, eo_p0, j & 31), pA1 = __shfl_sync(0xffffffffu, eo_p1, j & 31);
        const int pB0 = __shfl_sync(0xffffffffu, eo_p0, (j + 1) & 31), pB1 = __shfl_sync(0xffffffffu, eo_p1, (j + 1) & 31);
        const int va = j < 32 ? pA0 : pA1, vb = j + 1 < 32 ? pB0 : pB1;
        int a, b;
        if (ti < nr) { a = min(rA - r0v, cr); b = min(rB - r0v, cr); }
        else { a = cr + min(va - p0v, cp); b = cr + min(vb - p0v, cp); }
        if (ti < ntl) { S.es[ti] = (short)a; S.ee[ti] = (short)b; }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bars_s + ESB * 8);
#pragma unroll
      for (int k = 0; k < 8; k++) rb_pre[k] = __ldg(p.rbias + k * 32 + lane);
      gs1_pre = __ldg(p.gs1 + lane);
      gs2_pre = __ldg(p.gs2 + lane);
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel""")
rep("  const bool fused = p.pp != nullptr;\n", "  const bool fused = p.pp != nullptr || pm;\n")

# ---------------- the old prologue only without pmode; pmode's own per-role pooler phase ----------------
rep("""  if (fused) {   // T = 1: token 0's top-8 (moeprep's warp code) and its RMS-normalized row, in every CTA""",
    """  if (!pm) {
  if (fused) {   // T = 1: token 0's top-8 (moeprep's warp code) and its RMS-normalized row, in every CTA""")
PM_BLOCK = r'''  } else {
    // ================= pmode: the pooler GEMV phase (no CTA-wide sync from here on) =================
    if (warp == W_PROD) {
      if (lane == 0) {
        for (int i = 0; i < npst; i++) {   // i < npre: weight tiles issued before the PDL wait
          const int slot = i % NSLOT;
          const uint32_t fb = bars_s + slot * 8;
          if (i >= npre) {
            mbar_wait(bars_s + (NSLOT + slot) * 8, ((i / NSLOT) & 1) ^ 1);
            pm_issue_w(i);
          }
          for (int hh = 0; hh < PTS; hh++) {   // the tiles' h chunks (token rows t < T, 64 k each)
            const int ti = PTS * i + hh;
            if (ti < ntl) {
              const int kc = pm_tile(ti) & (PKC - 1);
              for (int t = 0; t < p.T; t++)
                tma_load_ef(smem_u32(smem + PART_OFF + slot * PHB + 64 + hh * 1024 + t * 128), p.ph + (size_t)t * 8192 + kc * 64, 128, fb, polk);
            }
          }
        }
      }
      M8T(43);
      __syncwarp();
      asm volatile("bar.sync 9, 64;" ::: "memory");   // the reducer's routing tables
      M8T(44);
    } else if (warp < NCW) {
      const int g = lane >> 2, c = lane & 3, grp = warp >> 3, wr = warp & 7;
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      int crb = -1;
      auto flush = [&]() {   // this warp's 16 rows x T columns of row block crb -> the accumulators
        if (crb < 0) return;
        const int row = crb * 128 + 16 * wr + g;
        float* dst = crb < PRB ? ppw : lga;
        const int ld = crb < PRB ? 4096 : 256, r_ = crb < PRB ? row : ((row - PRB * 128) & 255);
        if (2 * c < p.T) {
          atomicAdd(dst + (size_t)(2 * c) * ld + r_, acc[0]);
          atomicAdd(dst + (size_t)(2 * c) * ld + r_ + 8, acc[2]);
        }
        if (2 * c + 1 < p.T) {
          atomicAdd(dst + (size_t)(2 * c + 1) * ld + r_, acc[1]);
          atomicAdd(dst + (size_t)(2 * c + 1) * ld + r_ + 8, acc[3]);
        }
        acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
        crb = -1;
      };
      // tiles of a stage: group 0 (warps 0..7) takes tiles 0 and 2, group 1 (warps 8..15) tile 1
      auto tgrp = [&](int ti) -> int { return (ti % PTS) == 1 ? 1 : 0; };
      int lastr = -1;   // this group's last router tile
      for (int ti = nr - 1; ti >= 0 && ti >= nr - PTS; ti--)
        if (tgrp(ti) == grp) { lastr = ti; break; }
      if (lastr < 0) {   // no router tile for this warp group
        __syncwarp();
        if (lane == 0) mbar_arrive(bars_s + RDN * 8);
      }
      const int4* esl = reinterpret_cast<const int4*>(smem + PART_OFF + ESO);
      mbar_wait(bars_s + ESB * 8, 0);
      for (int i = 0; i < npst; i++) {
        const int slot = i % NSLOT;
        mbar_wait(bars_s + slot * 8, (i / NSLOT) & 1);
        if (i == 0) M8T(40);
        if (i == npst - 1) M8T(42);
#pragma unroll 1
        for (int hh = grp; hh < PTS; hh += 2) {
          const int ti = PTS * i + hh;
          if (ti >= ntl) break;
          const int rb = pm_tile(ti) >> 7;
          if (rb != crb) { flush(); crb = rb; }
          const unsigned char* hb = smem + PART_OFF + slot * PHB;
          uint32_t A[4][4];
          ct_decode(ring + slot * STAGE + hh * CT_DATA, *reinterpret_cast<const uint32_t*>(hb + hh * 16), wr, lane, A);
          const __nv_bfloat16* hs = reinterpret_cast<const __nv_bfloat16*>(hb + 64 + hh * 1024) + (g < p.T ? g : 0) * 64 + 2 * c;
#pragma unroll
          for (int s4_ = 0; s4_ < 4; s4_++) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(hs + 16 * s4_);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(hs + 16 * s4_ + 8);
            mma16816(acc, A[s4_][0], A[s4_][1], A[s4_][2], A[s4_][3], b0, b1);
          }
#ifndef M8_NOESC
          {   // this tile's escapes in this warp's 16 rows: out[t][row] += (w - stand-in) h[t][k] (h from the stage)
            const int kc_ = pm_tile(ti) & (PKC - 1), r16 = rb * 128 + 16 * wr;
            for (int e = S.es[ti] + lane; e < S.ee[ti]; e += 32) {
              const int4 r = esl[e];
              if ((r.x >> 7) == rb && (r.y >> 6) == kc_ && (unsigned)(r.x - r16) < 16u) {
                const float dv = __int_as_float(r.z) - __int_as_float(r.w);
                float* o = r.x < PRB * 128 ? ppw : lga;
                const int ld = r.x < PRB * 128 ? 4096 : 256, r2 = r.x < PRB * 128 ? r.x : ((r.x - PRB * 128) & 255);
                const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(hb + 64 + hh * 1024) + (r.y & 63);
                for (int t = 0; t < p.T; t++) atomicAdd(o + (size_t)t * ld + r2, dv * __bfloat162float(hk[t * 64]));
              }
            }
          }
#endif
          if (ti == lastr) {   // this group's last router tile: its logits partials, then the reducer
            M8T(41);
            flush();
            __threadfence();
            __syncwarp();
            if (lane == 0) mbar_arrive(bars_s + RDN * 8);
          }
        }
        __syncwarp();
        if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
      }
      flush();
      __threadfence();
      // grid barrier: every CTA's pooler partials and escapes are in (the reducer joins bar 8 after its tables)
      asm volatile("bar.sync 8, %0;" ::"n"(NCW * 32 + 32) : "memory");
      M8T(56);
      if (tid == 0) {
        if (atomicAdd(p.pbar + 2, 1u) == (unsigned)G_ - 1) { atomicExch(p.pbar + 2, 0u); __threadfence(); atomicAdd(p.pbar + 3, 1u); }
        else { while (ld_acq_u32(p.pbar + 3) == gB0) {} }
      }
      asm volatile("bar.sync 10, %0;" ::"n"(NCW * 32) : "memory");
      M8T(57);
      if (warp >= 1 && warp <= 8) {   // the pooler row's sum of squares (warps 1..8, 16 values per thread)
        float pv[16];
@@SSP@@    }
    } else {   // reducer warp: router counter, routing, tables (the escapes are the consumers')
      const float gs1v = gs1_pre, gs2v = gs2_pre;
      mbar_wait(bars_s + RDN * 8, 0);   // our consumer warps' router partials (and their tiles' escapes) are out, fenced
      M8TR(50);
      if (lane == 0 && atomicAdd(p.pbar, 1u) == (unsigned)G_ - 1) { atomicExch(p.pbar, 0u); __threadfence(); atomicAdd(p.pbar + 1, 1u); }
      if (lane == 0) { while (ld_acq_u32(p.pbar + 1) == gR0) {} }
      __syncwarp();
      M8TR(58);
      {   // token 0's routing from the complete logits (moeprep's warp code)
@@ROUTE@@      }
      __syncwarp();   // S.gids before the table build
      M8TR(39);
      {
@@TAB@@      }
      __syncwarp();
      M8TR(47);
      asm volatile("bar.arrive 9, 64;" ::: "memory");   // tables -> the producer
      {   // escapes beyond the shared-memory list (none at the scored sizes): from global
        const int nr_e = S.erng[1] - S.erng[0], np_e = S.erng[3] - S.erng[2];
        const int cr = min(nr_e, EMAX), cp = min(np_e, EMAX - cr);
        auto esc_g = [&](int e0, int e1) {
          for (int e = e0 + lane; e < e1; e += 32) {
            const int4 r = p.pesc[e];
            const float dv = __int_as_float(r.z) - __int_as_float(r.w);
            float* o = r.x < PRB * 128 ? ppw : lga;
            const int ld = r.x < PRB * 128 ? 4096 : 256, r2 = r.x < PRB * 128 ? r.x : ((r.x - PRB * 128) & 255);
            for (int t = 0; t < p.T; t++) atomicAdd(o + (size_t)t * ld + r2, dv * __bfloat162float(p.ph[(size_t)t * 8192 + r.y]));
          }
        };
        esc_g(S.erng[0] + cr, S.erng[1]);   // (router-tile overflow would be late for the routing: EMAX >> any CTA's count)
        esc_g(S.erng[2] + cp, S.erng[3]);
      }
      {   // zero the other parity's accumulators (this CTA's share): the next call's
        float* zp = p.ppbuf + (size_t)((gB0 & 1) ^ 1) * (p.T * 4096);
        float* zl = p.lgbuf + (size_t)((gB0 & 1) ^ 1) * (p.T * 256);
        for (int i = b_ * 32 + lane; i < p.T * 4096; i += G_ * 32) zp[i] = 0.f;
        for (int i = b_ * 32 + lane; i < p.T * 256; i += G_ * 32) zl[i] = 0.f;
      }
      __threadfence();
      asm volatile("bar.arrive 8, %0;" ::"n"(NCW * 32 + 32) : "memory");   // escapes + tables -> the consumers
    }
  }
  if (!pm) __syncthreads();
  M8T(2);
  const int U = S.U, E = S.E,'''
PM_BLOCK = PM_BLOCK.replace("@@SSP@@", ssp_code).replace("@@ROUTE@@", route_code).replace("@@TAB@@", tab_code)
rep("""  __syncthreads();
  M8T(2);
  const int U = S.U, E = S.E,""", PM_BLOCK)
rep("""#ifndef M8_RELARR
  if (Dg == 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  else
#endif
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");""",
    """  if (!pm) {   // (pmode: arrived at entry)
#ifndef M8_RELARR
  if (Dg == 0) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  else
#endif
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
  }""")

# ---------------- producer: no bar 6 in pmode; stage count continues; the consumers' row loads after pnearly ----------------
rep("""    asm volatile("bar.sync 6, %0;" ::"n"((NCW + 1) * 32) : "memory");
    M8T(54);""", """    if (!pm) asm volatile("bar.sync 6, %0;" ::"n"((NCW + 1) * 32) : "memory");
    else if (lane != 0) asm volatile("barrier.sync 11, %0;" ::"n"((NCW + 1) * 32) : "memory");
    M8T(54);""")
rep("""      uint64_t pol = pol_first;
      int n = 0;
      auto issue = [&](const uint8_t* src) {
        const int slot = n % NSLOT;""", """      uint64_t pol = pol_first;
      int n = pm ? npst : 0;
      bool synced = !pm;
      auto issue = [&](const uint8_t* src) {
        if (!synced && n - npst >= p.pnearly) {   // pmode: the consumers' token-row loads go out before more weight bytes
          asm volatile("barrier.sync 11, %0;" ::"n"((NCW + 1) * 32) : "memory");
          synced = true;
          M8T(46);
        }
        if (pm && n == npst) M8T(45);
        const int slot = n % NSLOT;""")
rep("""        claim_finish();
        if (ui == UL_END) break;
      }
    }
    __syncwarp();""", """        claim_finish();
        if (ui == UL_END) break;
      }
      if (!synced) asm volatile("barrier.sync 11, %0;" ::"n"((NCW + 1) * 32) : "memory");
    }
    __syncwarp();""")

# ---------------- consumers: stage count continues; token rows from the active accumulator; bar 11 ----------------
rep("""    const int g = lane >> 2, c = lane & 3;
    int n = 0;
    // B of the W13 m-tiles for unit ui""", """    const int g = lane >> 2, c = lane & 3;
    int n = pm ? npst : 0;
    // B of the W13 m-tiles for unit ui""")
rep("        const float* pr = p.pp + warp * KPW + 16 * c;\n", "        const float* pr = ppa + warp * KPW + 16 * c;\n")
rep("""    asm volatile("bar.arrive 6, %0;" ::"n"((NCW + 1) * 32) : "memory");   // first loads issued: the producer may start""",
    """    if (!pm) asm volatile("bar.arrive 6, %0;" ::"n"((NCW + 1) * 32) : "memory");   // first loads issued: the producer may start
    else asm volatile("bar.arrive 11, %0;" ::"n"((NCW + 1) * 32) : "memory");""")

# ---------------- host: moe8_run_p ----------------
rep("""void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask) {
  const int T = (int)out.size(0);""", """// pmode (T = 1): pooler + router GEMV, routing and the experts in one kernel. ids / wts are outputs.
void moe8_run_p(torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
                torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pwt, torch::Tensor pesc_off, torch::Tensor pesc,
                torch::Tensor h, torch::Tensor ppbuf, torch::Tensor lgbuf, torch::Tensor rbias, torch::Tensor gain,
                torch::Tensor pbar, int64_t nearly) {
  m8::Params p = {};
  TORCH_CHECK(h.size(0) == 1 && h.size(1) == 8192, "moe8 pmode: T = 1");
  p.pmode = 1;
  p.pnearly = (int)nearly;
  p.pwt = pwt.data_ptr<uint8_t>();
  p.pesc_off = pesc_off.data_ptr<int>();
  p.pesc = reinterpret_cast<const int4*>(pesc.data_ptr<int>());
  p.ph = reinterpret_cast<const __nv_bfloat16*>(h.data_ptr());
  p.ppbuf = ppbuf.data_ptr<float>();
  p.lgbuf = lgbuf.data_ptr<float>();
  p.pbar = reinterpret_cast<unsigned*>(pbar.data_ptr<int>());
  p.pp = p.ppbuf; p.lg = p.lgbuf; p.rbias = rbias.data_ptr<float>(); p.gain = gain.data_ptr<float>();
  p.ids_out = ids.data_ptr<int>(); p.wts_out = wts.data_ptr<float>();
  p.x = p.ph;   // (unused: the token row is bf16(p * gain))
  p.ids = ids.data_ptr<int>();
  p.ls_ptr = ls.data_ptr<int>();
  p.T = 1;
  p.w1 = w1.data_ptr<uint8_t>();
  p.w2q = w2q.data_ptr<uint8_t>();
  p.gs1 = gs1.data_ptr<float>();
  p.gs2 = gs2.data_ptr<float>();
  p.z = z.data_ptr<float>();
  grid &= 0xFFFF;
  static bool init = false;
  if (!init) {
    cudaFuncSetAttribute(m8::moe8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, m8::SMEM_BYTES);
    init = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)(grid & ~1LL));
  cfg.blockDim = dim3(m8::NTHREADS);
  cfg.dynamicSmemBytes = m8::SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, m8::moe8_kernel, p) == cudaSuccess, "moe8 pmode launch");
}

void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask) {
  const int T = (int)out.size(0);""")
# the first moe8_run's static init flag: moe8_run_p has its own; both set the same attribute (harmless)
rep("""void moe8_trace(torch::Tensor out);
void moe8c_slices(int64_t s);
\"\"\"""", """void moe8_trace(torch::Tensor out);
void moe8c_slices(int64_t s);
void moe8_run_p(torch::Tensor ids, torch::Tensor wts, torch::Tensor ls, torch::Tensor w1, torch::Tensor w2q, torch::Tensor gs1,
                torch::Tensor gs2, torch::Tensor z, int64_t grid, torch::Tensor pwt, torch::Tensor pesc_off, torch::Tensor pesc,
                torch::Tensor h, torch::Tensor ppbuf, torch::Tensor lgbuf, torch::Tensor rbias, torch::Tensor gain,
                torch::Tensor pbar, int64_t nearly);
\"\"\"""")
open(D + "moe8_src_p.py", "w").write(s)
print("wrote", D + "moe8_src_p.py", len(s))
