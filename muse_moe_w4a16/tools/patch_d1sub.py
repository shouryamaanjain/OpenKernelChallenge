"""D1_SUB4: D1K consumes each 36 KB unit in four sub-transfers instead of one.

A consumer warp waited for the slot's single full barrier (all 36 KB landed) before its first MMA, so every CTA
finished its last unit one whole unit-compute (~0.97 us on the H200) after the unit's last byte, and every end-zone
unit (claimed just in time) paid its full transfer before any math. With D1_SUB4 the producer issues a unit as four
sub-transfers, each with its own full barrier: sub-transfer s = granules [4s, 4s + 4) and [16 + 4s, 16 + 4s + 4)
(two 4.5 KB bulk copies, one barrier), and consumer warp k's G-th granule is 16 (k >> 2) + 4 G + (k & 3) (was 4 k + G):
granule G of every warp lands with sub-transfer G, so a warp works on the unit while it streams in and has a quarter of
it left after the last byte. Each warp keeps its K half (granules [16 h, 16 h + 16)): the aux warp's per-half phase-1
B prefetch is unchanged. The shared-memory layout of a slot is unchanged (granule i at i x GRAN); B fragments follow
the new K mapping. Sub-transfer 3 completes the slot's original full barrier (the producer's DEPTH / ENDD throttles
wait on it); sub-transfers 0-2 use new barriers after the partial-sum barriers.
-DD1_SUB4 (NCW 8 only; not with D1_CSC / D1_EARLY / D1_TMACUT / D1_NCW16). Applies to dev/d1k.py (D1K_CUDA) or a
hybrid file's _D1K_CUDA.
usage: python tools/patch_d1sub.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
key = '_D1K_CUDA = r"""' if '_D1K_CUDA = r"""' in full else 'D1K_CUDA = r"""'
_a = full.index(key) + len(key)
_b = full.index('"""', _a)
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8;",
    """#ifdef D1_SUB4
#if defined(D1_NCW16) || defined(D1_CSC) || defined(D1_EARLY) || defined(D1_TMACUT)
#error "D1_SUB4: NCW 8 only, not with D1_CSC / D1_EARLY / D1_TMACUT"
#endif
#ifndef D1_SUBN
#define D1_SUBN 4  // sub-transfers per unit: 4 (one granule of every warp each) or 2 (two)
#endif
// D1_SUB4: sub-transfer barriers 0..2 of each slot (the last is the slot's full barrier), after the partial-sum barriers
constexpr int SUB_OFF = 2 * NSLOT * 8 + 2 * NPART * 8;
constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8 + 3 * NSLOT * 8;
#else
constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8;
#endif""")
rep("      mbar_init(bfull + s * 8, 1);\n      mbar_init(bempty + s * 8, NCW);\n",
    "      mbar_init(bfull + s * 8, 1);\n      mbar_init(bempty + s * 8, NCW);\n"
    "#ifdef D1_SUB4\n      for (int h = 0; h < 3; h++) mbar_init(bars + SUB_OFF + (s * 3 + h) * 8, 1);\n#endif\n")
# phase-0 B fragments (x[0]) at entry: the new K mapping
rep("""    const uint4* src = reinterpret_cast<const uint4*>(p.x + kbase);
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = g == 0 ? __ldg(src + j * 8) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = g == 0 ? __ldg(src + j * 8 + 1) : make_uint4(0u, 0u, 0u, 0u);
    }""", """#ifdef D1_SUB4
    // granule G of this warp: 16 (warp >> 2) + 4 G + (warp & 3); 64-K group j = 2 G + jj (uint4 = 8 features)
    const uint4* src = reinterpret_cast<const uint4*>(p.x) + 2 * c;
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      const int o = (16 * (warp >> 2) + 4 * (j >> 1) + (warp & 3)) * 16 + (j & 1) * 8;
      bq[j][0] = g == 0 ? __ldg(src + o) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = g == 0 ? __ldg(src + o + 1) : make_uint4(0u, 0u, 0u, 0u);
    }
#else
    const uint4* src = reinterpret_cast<const uint4*>(p.x + kbase);
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = g == 0 ? __ldg(src + j * 8) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = g == 0 ? __ldg(src + j * 8 + 1) : make_uint4(0u, 0u, 0u, 0u);
    }
#endif""")
# producer: the end marker completes every sub-barrier of the slot; units go out as four sub-transfers
rep("""          descs[slot] = -1;  // end of this CTA's units: a plain arrival completes the slot's phase
          mbar_arrive(bfull + slot * 8);
          break;""", """          descs[slot] = -1;  // end of this CTA's units: a plain arrival completes the slot's phase
#ifdef D1_SUB4
          for (int h = 0; h < D1_SUBN - 1; h++) mbar_arrive(bars + SUB_OFF + (slot * 3 + h) * 8);
#endif
          mbar_arrive(bfull + slot * 8);
          break;""")
rep("""        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);""", """#ifdef D1_SUB4
        // four sub-transfers, granule G of every consumer warp in sub-transfer G (two 4.5 KB copies each)
#pragma unroll
        for (int h = 0; h < D1_SUBN; h++) {
          constexpr int GS = 16 / D1_SUBN;  // granules of each K half per sub-transfer
          const uint32_t bs = h < D1_SUBN - 1 ? bars + SUB_OFF + (slot * 3 + h) * 8 : bfull + slot * 8;
          mbar_expect_tx(bs, 2 * GS * GRAN);
          tma_load_ef(ring_s + slot * STAGE + GS * h * GRAN, src + GS * h * GRAN, GS * GRAN, bs, pol);
          tma_load_ef(ring_s + slot * STAGE + (16 + GS * h) * GRAN, src + (16 + GS * h) * GRAN, GS * GRAN, bs, pol);
        }
#else
        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
#endif""")
# consumer: wait for sub-transfer 0 (the descriptor is visible with it), the rest inside the MMA loop
rep("""#else
      mbar_wait(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
#endif
#ifdef D1_PROF
      long long pc1 = clock64();""", """#elif defined(D1_SUB4)
      mbar_wait(D1_SUBN > 1 ? bars + SUB_OFF + (slot * 3) * 8 : bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);  // sub-transfer 0 (the rest: stage_mma_sub)
#ifdef D1_SUB4W
      // TIMING DIAGNOSTIC: every sub-transfer before the math (the split's cost without its overlap)
      for (int h = 1; h < D1_SUBN; h++)
        mbar_wait(h < D1_SUBN - 1 ? bars + SUB_OFF + (slot * 3 + h) * 8 : bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
#endif
#else
      mbar_wait(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
#endif
#ifdef D1_PROF
      long long pc1 = clock64();""")
rep("""        const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + kbase / 8;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq[j][0] = g == 0 ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }""", """#ifdef D1_SUB4
        const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + 2 * c;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          const int o = (16 * (warp >> 2) + 4 * (j >> 1) + (warp & 3)) * 16 + (j & 1) * 8;
          bq[j][0] = g == 0 ? bb[o] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? bb[o + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
#else
        const uint4* bb = reinterpret_cast<const uint4*>(smem + BBUF_OFF + (size_t)(k % NBB) * HD * 2) + kbase / 8;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq[j][0] = g == 0 ? bb[j * 8] : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? bb[j * 8 + 1] : make_uint4(0u, 0u, 0u, 0u);
        }
#endif""")
rep("""#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else""", """#if defined(D1_SUB4) && !defined(D1_NOMMA)
      stage_mma_sub(ring + slot * STAGE, warp, lane, bq, acc, bars + SUB_OFF + (slot * 3) * 8, bfull + slot * 8,
                    (uint32_t)(n / NSLOT) & 1u);
#elif !defined(D1_NOMMA)
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else""")
# the sub-transfer MMA loop (after stage_mma)
rep("""#ifdef D1_EARLY
// D1_EARLY: the same MMA loop from this warp's piece of the stage, copied into registers first""", """#ifdef D1_SUB4
// D1_SUB4: this warp's granule G is 16 (warp >> 2) + 4 G + (warp & 3); it landed with sub-transfer G (sub-transfer 0
// was waited for by the caller; 1, 2 on the slot's sub-barriers, 3 on its full barrier)
__device__ __forceinline__ void stage_mma_sub(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2],
                                              float (&acc)[4], uint32_t bsub, uint32_t bfull_slot, uint32_t par) {
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16: the multiply stays an IMAD)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
    // granule G landed with sub-transfer G / (GPW / D1_SUBN)
    if (G > 0 && G % (GPW / D1_SUBN) == 0) {
      const int h = G / (GPW / D1_SUBN);
      mbar_wait(h < D1_SUBN - 1 ? bsub + h * 8 : bfull_slot, par);
    }
    const unsigned char* gr = st_smem + (16 * (warp >> 2) + 4 * G + (warp & 3)) * GRAN;
    const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      const int j = 2 * G + jj;
      const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
      const uint32_t Sp = scale2p(sw, jj * 2, k16);
#pragma unroll
      for (int s = 0; s < 4; s++) {
        uint32_t a0, a1, a2, a3;
        dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
        const uint4& b = bq[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) acc[k] += acc2[k];
}
#endif

#ifdef D1_EARLY
// D1_EARLY: the same MMA loop from this warp's piece of the stage, copied into registers first""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
