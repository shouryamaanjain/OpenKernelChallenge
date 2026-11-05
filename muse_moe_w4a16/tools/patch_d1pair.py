"""D1_PAIR (needs D1_NCW16): D1K work items of two units. The producer claims ITEMS (queue index i -> units 2i, 2i + 1:
the same expert and kind, since 512 and 256 are even) and streams both units into consecutive ring slots; each of the
16 consumer warps decodes its 256 K of BOTH units against the same B fragments (stage_mma2: 32 words per lane per
item, as the 8-warp production loop does per unit) and posts 32 partial sums; the reducer takes one item per partial
buffer (lanes 0-15 the first unit's 16 rows, lanes 16-31 the second's). Per unit: half the claims, waits, posts and
reducer passes; 4 consumer warps per SM sub-partition without halving the per-item work (bench/aipc mode 7: -10.2%
per unit vs -8.2% for NCW16 alone). Claims, the end zone (D1_ENDX x G items) and the static start count items.
Partial buffers: D1_NPART (default 4 items with D1_PAIR, 8 units without).
usage: python tools/patch_d1pair.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('_D1K_CUDA = r"""')
_b = full.index('"""', _a + 20)
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:200])
    src = src.replace(old, new)


# ---- constants
rep("""constexpr int NPART = 8;""", """#ifdef D1_PAIR
#ifndef D1_NCW16
#error "D1_PAIR needs D1_NCW16"
#endif
#if defined(D1_EARLY) || defined(D1_P0Z) || defined(D1_COMB1) || defined(D1_CNTHINT) || !defined(D1_LEAN) || !defined(D1_REDLEAN)
#error "D1_PAIR: production flag set only (LEAN, REDLEAN; no EARLY / P0Z / COMB1 / CNTHINT)"
#endif
constexpr int NPP = 2;  // D1_PAIR: units per work item
#ifndef D1_NPART
#define D1_NPART 4
#endif
#else
constexpr int NPP = 1;
#ifndef D1_NPART
#define D1_NPART 8
#endif
#endif
constexpr int NPART = D1_NPART;  // partial-sum buffers (one item each)""")
rep("""constexpr int BAR_OFF = PART_OFF + NPART * NCW * 16 * 4;""",
    """constexpr int BAR_OFF = PART_OFF + NPART * NCW * 16 * NPP * 4;""")

# ---- stage_mma2: both units of an item against the same B fragments
rep("""#ifdef D1_EARLY
// D1_EARLY: the same MMA loop from this warp's piece of the stage""", """#ifdef D1_PAIR
// D1_PAIR: this warp's 256 K of two units (ring slots sa / sb) against the same B fragments, interleaved per k-step
__device__ __forceinline__ void stage_mma2(const unsigned char* sa, const unsigned char* sb, int warp, int lane,
                                           const uint4 (&bq)[JPW][2], float (&acc)[4], float (&accb)[4]) {
  const unsigned char* pa = sa + warp * GPW * GRAN;
  const unsigned char* pb = sb + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f}, accb2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    const unsigned char* ga = pa + G * GRAN;
    const unsigned char* gb = pb + G * GRAN;
    const uint32_t swa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
    const uint32_t swb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 qa = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
      const uint4 qb = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      const uint32_t Spa = scale2p(swa, jj * 2, k16), Spb = scale2p(swb, jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        const uint4& b = bq[j][s >> 1];
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(qa, s), Spa, a0, a1, a2, a3);
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        dequant_p(sel4(qb, s), Spb, a0, a1, a2, a3);
        mma16816((s & 1) ? accb2 : accb, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) { acc[k] += acc2[k]; accb[k] += accb2[k]; }
}
#endif

#ifdef D1_EARLY
// D1_EARLY: the same MMA loop from this warp's piece of the stage""")

# ---- producer: items
rep("""      const int U = 768 * E;
#ifndef D1_NCLAIM""", """      const int U = 768 * E / NPP;  // queue entries: units (D1_PAIR: items of two units)
#ifndef D1_NCLAIM""")
rep("""        if (q >= U) {
          descs[slot] = -1;  // end of this CTA's units: a plain arrival completes the slot's phase
          mbar_arrive(bfull + slot * 8);
          break;
        }
        int kind, k, mt;
        unit_dec(q, E, kind, k, mt);""", """        if (q >= U) {
          descs[slot] = -1;  // end of this CTA's units: a plain arrival completes the slot's phase
          mbar_arrive(bfull + slot * 8);
          break;
        }
#ifdef D1_PAIR
        const int qi = q;
#pragma unroll 1
        for (int hh = 0; hh < NPP; hh++) {  // the item's units, consecutive slots
        const int q = qi * NPP + hh;
        const int slot = n % NSLOT;
        if (hh > 0 && n >= NSLOT) mbar_wait_s(bempty + slot * 8, (uint32_t)((n / NSLOT) - 1) & 1u);
#endif
        int kind, k, mt;
        unit_dec(q, E, kind, k, mt);""")
rep("""        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
        if (n == 0) TR(1);
        n++;
      }
    }
  } else if (warp >= W_RED) {""", """        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
        if (n == 0) TR(1);
        n++;
#ifdef D1_PAIR
        }
#endif
      }
    }
  } else if (warp >= W_RED) {""")

# ---- reducer: one item per partial buffer
rep("""      float v = 0.f;
      if (lane < 16) {
#pragma unroll
        for (int w = 0; w < NCW; w++) v += partb[(pb * NCW + w) * 16 + lane];
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(bpempty + pb * 8);  // (the partials are in registers)
      int kind, k, mt;
      unit_dec(q, E, kind, k, mt);
      const int sl = M.slot[k];
      if (kind == 1) {
        const float up = __shfl_sync(FULL, v, (lane & 7) + 8);
        if (lane < 8) {
          const float gsc = M.g1[k];
          const float ga = v * gsc, ua = up * gsc;
          p.inter[(size_t)(par * 8 + sl) * HD + 8 * mt + lane] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
        }
      } else {""", """      float v = 0.f;
#ifdef D1_PAIR
      // lanes 0-15: the item's first unit's 16 rows, lanes 16-31: the second unit's
#pragma unroll
      for (int w = 0; w < NCW; w++) v += partb[(pb * NCW + w) * 32 + lane];
      const int hl = lane & 15, hb = lane & 16;
#else
      if (lane < 16) {
#pragma unroll
        for (int w = 0; w < NCW; w++) v += partb[(pb * NCW + w) * 16 + lane];
      }
      const int hl = lane, hb = 0;
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive(bpempty + pb * 8);  // (the partials are in registers)
      int kind, k, mt;
      unit_dec(q + (hb >> 4), E, kind, k, mt);  // (D1_PAIR: per half warp; kind and expert are the same)
      const int sl = M.slot[k];
      if (kind == 1) {
        const float up = __shfl_sync(FULL, v, hb | ((lane & 7) + 8));
        if (hl < 8) {
          const float gsc = M.g1[k];
          const float ga = v * gsc, ua = up * gsc;
          p.inter[(size_t)(par * 8 + sl) * HD + 8 * mt + hl] = to_bf16(ga / (1.f + __expf(-ga)) * ua);
        }
      } else {""")
rep("""        if (lane < 16) {
          p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + lane] = zb;
#ifndef D1_REDLEAN
          while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
#endif
          u = __bfloat162float(zb) * (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF)[16 * mt + lane]));
          u *= u;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) u += __shfl_xor_sync(FULL, u, o);
        if (lane < D1_SSPR) p.ssp[(size_t)lane * 4096 + (size_t)(par * 8 + sl) * 256 + mt] = u;  // (lanes 0-15 hold the sum)""",
    """        if (hl < 16) {
          p.zbuf[(size_t)(par * 8 + sl) * HD + 16 * mt + hl] = zb;
#ifndef D1_REDLEAN
          while (!ld_acquire_cta(&M.pwok)) __nanosleep(32);
#endif
          u = __bfloat162float(zb) * (1.f + __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF)[16 * mt + hl]));
          u *= u;
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) u += __shfl_xor_sync(FULL, u, o);
        if (hl < D1_SSPR) p.ssp[(size_t)hl * 4096 + (size_t)(par * 8 + sl) * 256 + mt] = u;  // (each half's 16 lanes hold its sum)""")
rep("""#ifdef D1_REDLEAN
      if (lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(prog_s), "r"(q) : "memory");""",
    """#ifdef D1_REDLEAN
      if (lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(prog_s), "r"(q + NPP - 1) : "memory");""")  # (q: the item's first unit)

# ---- aux warp: progress / dq are in units (D1_PAIR: the reducer and consumers store unit indices)
# ---- consumers
rep("""#pragma unroll 1
    for (;; n++) {
      const int slot = n % NSLOT;
#ifdef D1_PROF
      long long pc0 = clock64();
#endif""", """#pragma unroll 1
    for (;; n += NPP) {
      const int slot = n % NSLOT;
#ifdef D1_PROF
      long long pc0 = clock64();
#endif""")
rep("""#ifdef D1_LEAN
      const int qd = descs[slot];
      if (qd < 0) break;
      const int q = qd & 0x07ffffff;
#else""", """#ifdef D1_LEAN
      const int qd = descs[slot];
      if (qd < 0) break;
      const int q = qd & 0x07ffffff;  // (D1_PAIR: the item's first unit)
#ifdef D1_PAIR
      const int slot1 = (n + 1) % NSLOT;
#ifndef D1_PAIRSEQ
      mbar_wait(bfull + slot1 * 8, (uint32_t)((n + 1) / NSLOT) & 1u);
#endif
#endif
#else""")
rep("""#ifdef D1_DQA
      if (warp == 0 && lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(dq_s), "r"(q) : "memory");""",
    """#ifdef D1_DQA
      if (warp == 0 && lane == 0) asm volatile("st.shared.u32 [%0], %1;" ::"r"(dq_s), "r"(q + NPP - 1) : "memory");""")
rep("""      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef D1_EARLY
      stage_mma_reg(esw, eq4, warp, bq, acc);
#else
#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);""", """      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef D1_PAIR
      float accb[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef D1_PAIRSEQ
      // D1_PAIRSEQ: unit A as soon as it lands, then unit B (its landing overlaps A's math); B fragments shared
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot * 8);
      mbar_wait(bfull + slot1 * 8, (uint32_t)((n + 1) / NSLOT) & 1u);
      stage_mma(ring + slot1 * STAGE, warp, lane, bq, accb);
      __syncwarp();
      if (lane == 0) mbar_arrive(bempty + slot1 * 8);
#else
      stage_mma2(ring + slot * STAGE, ring + slot1 * STAGE, warp, lane, bq, acc, accb);
      __syncwarp();
      if (lane == 0) { mbar_arrive(bempty + slot * 8); mbar_arrive(bempty + slot1 * 8); }
#endif
#elif defined(D1_EARLY)
      stage_mma_reg(esw, eq4, warp, bq, acc);
#else
#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);""")
rep("""      // post this warp's partial sums of the unit's 16 rows (token column 0) for the reducer warp
      const int pb = n % NPART;
      if (n >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((n / NPART) - 1) & 1u);
      float* part = partb + (pb * NCW + warp) * 16;
      if (c == 0) { part[g] = acc[0]; part[8 + g] = acc[2]; }""", """      // post this warp's partial sums of the unit's 16 rows (token column 0) for the reducer warp
      const int ni = n / NPP;  // (D1_PAIR: items)
      const int pb = ni % NPART;
      if (ni >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((ni / NPART) - 1) & 1u);
      float* part = partb + (pb * NCW + warp) * 16 * NPP;
      if (c == 0) { part[g] = acc[0]; part[8 + g] = acc[2]; }
#ifdef D1_PAIR
      if (c == 0) { part[16 + g] = accb[0]; part[24 + g] = accb[2]; }
#endif""")
rep("""#pragma unroll 1
    for (int r = 0; r < NRED; r++, n++) {  // end of the units: an end marker for every reducer warp
      const int pb = n % NPART;
      if (n >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((n / NPART) - 1) & 1u);""", """    n /= NPP;  // (D1_PAIR: the partial buffers count items)
#pragma unroll 1
    for (int r = 0; r < NRED; r++, n++) {  // end of the units: an end marker for every reducer warp
      const int pb = n % NPART;
      if (n >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((n / NPART) - 1) & 1u);""")

# ---- D1_NSTAT: static queue entries per CTA before the claims (default 2, as before)
rep("""      if (U > 2 * G) {""", """#ifndef D1_NSTAT
#define D1_NSTAT 2  // static queue entries per CTA (b + G t, t < D1_NSTAT) before the first claim
#endif
      if (U > D1_NSTAT * G) {""")
rep("""        if (t < 2) {""", """        if (t < D1_NSTAT) {""")
rep("""          q = 2 * G + cq0;  // the oldest claim""", """          q = D1_NSTAT * G + cq0;  // the oldest claim""")
rep("""          q = 2 * G + atomicAdd(claim, 1);""", """          q = D1_NSTAT * G + atomicAdd(claim, 1);""")

# ---- D1_BPIPE: the aux warp's phase-1 B polls pipelined (two poll sets in flight)
rep("""      uint4 v[8];
      WD_DECL
#pragma unroll 1
      for (int ns = 64;; ns = min(ns * 2, 512)) {
        WD_CHECK("aux-poll");
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __ldcg(src + lane + 32 * i);
        bool st = false;
#pragma unroll
        for (int i = 0; i < 8; i++) st |= has_sent4(v[i]);
        if (!__any_sync(FULL, st)) break;
        __nanosleep(ns);
      }""", """      uint4 v[8];
      WD_DECL
#ifdef D1_BPIPE
      // D1_BPIPE (ns between polls): two poll sets in flight, the next issued before the previous is checked, so a
      // completed half is seen about one round trip after its last row lands (each serial poll waited behind the
      // SM's in-flight weight bytes; at E=2 the last expert's half 1 is on the critical path). Volatile loads keep
      // the issue order.
      {
        uint4 w[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = ldcg_v(src + lane + 32 * i);
#pragma unroll 1
        for (;;) {
          WD_CHECK("aux-poll");
          __nanosleep(D1_BPIPE);
#pragma unroll
          for (int i = 0; i < 8; i++) w[i] = ldcg_v(src + lane + 32 * i);
          bool st = false;
#pragma unroll
          for (int i = 0; i < 8; i++) st |= has_sent4(v[i]);
          if (!__any_sync(FULL, st)) break;
          __nanosleep(D1_BPIPE);
#pragma unroll
          for (int i = 0; i < 8; i++) v[i] = ldcg_v(src + lane + 32 * i);
          st = false;
#pragma unroll
          for (int i = 0; i < 8; i++) st |= has_sent4(w[i]);
          if (!__any_sync(FULL, st)) {
#pragma unroll
            for (int i = 0; i < 8; i++) v[i] = w[i];
            break;
          }
        }
      }
#else
#pragma unroll 1
      for (int ns = 64;; ns = min(ns * 2, 512)) {
        WD_CHECK("aux-poll");
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __ldcg(src + lane + 32 * i);
        bool st = false;
#pragma unroll
        for (int i = 0; i < 8; i++) st |= has_sent4(v[i]);
        if (!__any_sync(FULL, st)) break;
        __nanosleep(ns);
      }
#endif""")
rep("""__device__ __forceinline__ bool has_sent4(const uint4& v) {""", """__device__ __forceinline__ uint4 ldcg_v(const uint4* p) {  // (D1_BPIPE: a volatile L2 load, issue order kept)
  uint4 r;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
__device__ __forceinline__ bool has_sent4(const uint4& v) {""")

# ---- D1_PPOLL with D1_CHOIST: the routes' rows declared before the PPOLL branch (its 'else' captured the declaration)
rep("""  float zf[MAXE], sq[MAXE];
#ifdef D1_PPOLL
  if (!dry && E <= 4) {""", """  float zf[MAXE], sq[MAXE];
#if defined(D1_PPOLL) && defined(D1_CHOIST)
  int rowk[MAXE];  // (D1_CHOIST, hoisted above the PPOLL branch: its 'else' would scope the declaration)
#pragma unroll
  for (int k = 0; k < MAXE; k++) rowk[k] = k < E ? par * 8 + slots[k] : 0;
#endif
#ifdef D1_PPOLL
  if (!dry && E <= 4) {""")
rep("""#ifdef D1_CHOIST
  // D1_CHOIST: the routes' rows once, before the poll loop (re-read per poll they cost a shared-window base
  // computation and an LDS per route on every iteration of the call's critical tail)
  int rowk[MAXE];
#pragma unroll
  for (int k = 0; k < MAXE; k++) rowk[k] = k < E ? par * 8 + slots[k] : 0;
#endif""", """#if defined(D1_CHOIST) && !defined(D1_PPOLL)
  // D1_CHOIST: the routes' rows once, before the poll loop (re-read per poll they cost a shared-window base
  // computation and an LDS per route on every iteration of the call's critical tail)
  int rowk[MAXE];
#pragma unroll
  for (int k = 0; k < MAXE; k++) rowk[k] = k < E ? par * 8 + slots[k] : 0;
#endif""")

out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
