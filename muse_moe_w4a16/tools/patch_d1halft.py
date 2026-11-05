"""D1_HALFT (D1K, TIMING ONLY: wrong results, never submit): bound on finer end-game granularity. The LAST local
expert's W2 runs as 512 half-size queue units (18 KB TMAs: each warp does 2 granules = half its MMA work) instead of
256 full units, so the queue's end zone holds half-size units (end spread and the last unit's compute after its bytes
land both halve). Half 0 of an m-tile skips the z / ssp stores so the combine still waits for every m-tile's half 1.
A real version (8-row half units: two N columns of the bs-1 MMA carry the two K halves of a 32-K chunk) is only worth
building if this bound shows a clear H200 gain at E=2/3.
Default off = unchanged. usage: python tools/patch_d1halft.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
K0 = src.index('_D1K_CUDA = r"""')
K1 = src.index('"""', K0 + 20)


def rep(a, b):
    global src
    k = src.find(a, K0)
    assert K0 <= k < K1, (a[:80], k)
    assert src.find(a, k + 1, K1) < 0, ("not unique", a[:80])
    src = src[:k] + b + src[k + len(a):]


# queue decoding: kind 3 / 4 = half 0 / 1 of the last expert's W2 m-tile (D1_HALFT)
rep("""  const int perm = E <= D1_RTE ? D1_PERMLO : D1_PERM;
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * perm) & 255); }
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = (j * perm) & 255; }""",
    """  const int perm = E <= D1_RTE ? D1_PERMLO : D1_PERM;
  if (q < 512 * E) { kind = 1; k = q >> 9; mt = q & 511; mt = (mt & 256) | ((mt * perm) & 255); }
#ifdef D1_HALFT
  else if (q >= 768 * E - 256) { const int j = q - (768 * E - 256); kind = 3 + (j & 1); k = E - 1; mt = ((j >> 1) * perm) & 255; }
#endif
  else { const int j = q - 512 * E; kind = 2; k = j >> 8; mt = (j * perm) & 255; }""")
# queue length
rep("      const int U = 768 * E / NPP;  // queue entries: units (D1_PAIR: items of two units)",
    """#ifdef D1_HALFT
      static_assert(NPP == 1, "D1_HALFT: no D1_PAIR");
      const int U = 768 * E + 256;  // D1_HALFT: the last expert's 256 W2 m-tiles as 512 half units
#else
      const int U = 768 * E / NPP;  // queue entries: units (D1_PAIR: items of two units)
#endif""")
# producer: source / bytes / descriptor
rep("""        const uint8_t* src = kind == 1 ? p.w1 + ((size_t)e * 512 + mt) * STAGE : p.w2 + ((size_t)e * 256 + mt) * STAGE;
#ifdef D1_LEAN
        // q (bits 0-26), the expert k (27-29) and a B-switch flag (30): the consumers skip unit_dec and the compare
        const bool sw = kind == 2 && k != pk2;
        if (kind == 2) pk2 = k;
        descs[slot] = q | (k << 27) | (sw ? (1 << 30) : 0);
#else
        descs[slot] = q;
#endif
        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);""",
    """#ifdef D1_HALFT
        const uint8_t* src = kind == 1 ? p.w1 + ((size_t)e * 512 + mt) * STAGE
                                       : p.w2 + ((size_t)e * 256 + mt) * STAGE + (kind == 4 ? STAGE / 2 : 0);
        const uint32_t tb = kind >= 3 ? (uint32_t)(STAGE / 2) : (uint32_t)TMA_B;
#ifndef D1_LEAN
#error "D1_HALFT needs D1_LEAN"
#endif
        const bool sw = kind >= 2 && k != pk2;
        if (kind >= 2) pk2 = k;
        descs[slot] = q | (k << 27) | (sw ? (1 << 30) : 0) | (kind >= 3 ? (1 << 26) : 0);
        mbar_expect_tx(bfull + slot * 8, tb);
        tma_load_ef(ring_s + slot * STAGE, src, tb, bfull + slot * 8, pol);
#else
        const uint8_t* src = kind == 1 ? p.w1 + ((size_t)e * 512 + mt) * STAGE : p.w2 + ((size_t)e * 256 + mt) * STAGE;
#ifdef D1_LEAN
        // q (bits 0-26), the expert k (27-29) and a B-switch flag (30): the consumers skip unit_dec and the compare
        const bool sw = kind == 2 && k != pk2;
        if (kind == 2) pk2 = k;
        descs[slot] = q | (k << 27) | (sw ? (1 << 30) : 0);
#else
        descs[slot] = q;
#endif
        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
#endif""")
# consumer: the queue index field (bit 26 is the half flag)
rep("""      const int q = qd & 0x07ffffff;  // (D1_PAIR: the item's first unit)""",
    """#ifdef D1_HALFT
      const int q = qd & 0x03ffffff;
      const bool hu = (qd >> 26) & 1;
#else
      const int q = qd & 0x07ffffff;  // (D1_PAIR: the item's first unit)
#endif""")
# consumer: half units run half the granules
rep("""#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else""", """#ifndef D1_NOMMA
#ifdef D1_HALFT
      if (hu) stage_mma_h(ring + slot * STAGE, warp, lane, bq, acc);
      else
#endif
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else""")
# the half-unit MMA loop (2 granules per warp; timing only: the B fragments are the full unit's first half)
rep("""#ifdef D1_PAIR
// D1_PAIR: this warp's 256 K of two units""", """#ifdef D1_HALFT
// D1_HALFT (timing only): a half unit = 18 KB, warp w's 2 granules at w * 2 * GRAN
__device__ __forceinline__ void stage_mma_h(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[JPW][2],
                                            float (&acc)[4]) {
  const unsigned char* piece = st_smem + warp * 2 * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);
#pragma unroll
  for (int G = 0; G < 2; G++) {
    const unsigned char* gr = piece + G * GRAN;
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

#ifdef D1_PAIR
// D1_PAIR: this warp's 256 K of two units""")
# reducer: half 0 skips the stores (the combine waits for half 1's z / ssp)
rep("""      const int sl = M.slot[k];
      if (kind == 1) {
        const float up = __shfl_sync(FULL, v, hb | ((lane & 7) + 8));""",
    """      const int sl = M.slot[k];
#ifdef D1_HALFT
      if (kind == 3) {
        // (timing only: half 0 stores nothing)
      } else
#endif
      if (kind == 1) {
        const float up = __shfl_sync(FULL, v, hb | ((lane & 7) + 8));""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
