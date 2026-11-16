"""Apply the 16-m-tile route-row change to a copy of snap-X13's nvfp4_experts.cuh (exact-string edits; each must match
once). usage: python3 make_w16.py <in.cuh> <out.cuh>"""
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
E = []

# 1. unit geometry: route-row builds run 65-128 tokens as 16-m-tile units (run_w); the other builds keep wide units
E.append(("""constexpr int WMT_WIDE = 8;  // ... of a wide W unit, 65-128 tokens (one per consumer warp)
""", """constexpr int WMT_WIDE = 8;  // ... of a wide W unit, 65-128 tokens (one per consumer warp; not in route-row builds)
"""))
E.append(("""// W stage: a unit's m-tiles x one granule (128 K) of weights (one 3-D tensor-map copy), then the token tile
// (NV x 128 bf16). A wide stage (65-128 tokens) has half the m-tiles: each decoded weight word serves twice the tokens.
__host__ __device__ constexpr int wmt(int nv) {
  return nv > 64 ? WMT_WIDE : WMT;
}""", """// W stage: a unit's m-tiles x one granule (128 K) of weights (one 3-D tensor-map copy), then the token tile
// (NV x 128 bf16). A wide stage (65-128 tokens) has half the m-tiles: each decoded weight word serves twice the tokens.
// Route-row builds run 65-128 tokens as 16-m-tile units instead (run_w, two m-tiles per warp): half the units and
// token-tile reads per route, and the same wgmma (m64 tiles of 4 aligned m-tiles, N = the pass width) per row.
__host__ __device__ constexpr int wmt(int nv) {
  return nv > 64 && !ROUTE_ROWS ? WMT_WIDE : WMT;
}"""))
# 2. ring depth: the 16-m-tile 128-token slot (51,200 B) fits three times
E.append(("""constexpr int NSLOT = 4;
""", """constexpr int NSLOT = ROUTE_ROWS ? 3 : 4;  // route rows: three 51,200-B slots (16-m-tile stages at 128 tokens)
"""))
# 3. W unit costs for 16-m-tile units in route-row builds
E.append(("""// Wide units (8 m-tiles): WC64 x stage cycles / 1383, stage cycles measured on H100 (920 at 96, 1088 at 128 tokens);
// 80 and 112 are picked by hand between them (linear: 147 and 177). Not measured on H200.
constexpr int WC80 = 145, WC96 = 162, WC112 = 173, WC128 = 192;""",
"""// Wide units (8 m-tiles): WC64 x stage cycles / 1383, stage cycles measured on H100 (920 at 96, 1088 at 128 tokens);
// 80 and 112 are picked by hand between them (linear: 147 and 177). Not measured on H200.
// Route rows (16-m-tile units at 65-128 tokens): WC64 x stage cycles / 1383 with the stage replica's 16-m-tile cycles
// (H100, 3 slots, DRAM-streamed weights: 1634 at 96, 1875 at 112, 2098 at 128 tokens; 80 between 64 and 96).
constexpr int WC80 = ROUTE_ROWS ? 266 : 145, WC96 = ROUTE_ROWS ? 288 : 162, WC112 = ROUTE_ROWS ? 331 : 173,
              WC128 = ROUTE_ROWS ? 370 : 192;"""))
# 4. shared-memory map: the W13 staging tile overlays the partial sums and may be larger than them
E.append(("""constexpr int PART_OFF = RING_OFF + NSLOT * SLOT;  // partial sums [NPART][NCW][32 lanes] float4
constexpr int BAR_OFF = PART_OFF + NPART * NCW * 32 * 16;""",
"""constexpr int PART_OFF = RING_OFF + NSLOT * SLOT;  // partial sums [NPART][NCW][32 lanes] float4
// Bytes a W13 unit of nv tokens stages for W2 (its m-tiles x 8 inter features x nv tokens, bf16): a 16-m-tile unit
// stages a whole W2 token-tile stage (nv x 256 B), a wide unit half of one. The staging tile overlays the partial sums
// and extends past them when it is larger (route rows at 128 tokens: 32 KB against 16 KB).
__host__ __device__ constexpr int w13_stage_bytes(int nv) {
  return wmt(nv) * 8 * nv * 2;
}
constexpr int PART_SUMS = NPART * NCW * 32 * 16;
constexpr int W13T = !HAS_W_PATH                                    ? 0
                     : w13_stage_bytes(WMAXN) > w13_stage_bytes(64) ? w13_stage_bytes(WMAXN)
                                                                    : w13_stage_bytes(64);
constexpr int PART_BYTES = PART_SUMS > W13T ? PART_SUMS : W13T;
constexpr int BAR_OFF = PART_OFF + PART_BYTES;"""))
E.append(("""// A wide W13 unit is 64 inter features: half of a W2 token-tile stage, staged in the partial-sum buffers.
static_assert(
    !HAS_W_PATH || (NPART * NCW * 32 * 16 >= 64 * 256 && NPART * NCW * 32 * 16 >= WMAXN * 128), "W13 staging tile");""",
"""// The W13 staging tile holds what the widest unit of each geometry stages (run_w / run_wide check it again).
static_assert(
    !HAS_W_PATH || (PART_BYTES >= w13_stage_bytes(64) && PART_BYTES >= w13_stage_bytes(WMAXN)), "W13 staging tile");"""))
# 5. producer: the 8-row-box tensor maps only for wide units
E.append(("""        const bool wide = d.nv > 64;
        mbar_expect_tx(full, wmt(d.nv) * GRAN);""",
"""        const bool wide = wmt(d.nv) == WMT_WIDE;
        mbar_expect_tx(full, wmt(d.nv) * GRAN);"""))
# 6. W13 epilogue: the half-stage layout follows the unit's m-tile count, not the token count
E.append(("""  const int ks = (4 * (k >> 6) + (k >> 2 & 3)) & (NV > 64 ? 3 : 7);""",
"""  const int ks = (4 * (k >> 6) + (k >> 2 & 3)) & (wmt(NV) == WMT_WIDE ? 3 : 7);"""))
# 7. run_w: ring slot for any NSLOT (unsigned modulo: a mask when NSLOT is a power of two)
E.append(("""      // ring index arithmetic on non-negative values (NSLOT a power of two): masks instead of signed div / mod
      static_assert((NSLOT & (NSLOT - 1)) == 0, "WSLOTU");
      const int n = n0 + st, slot = (int)((unsigned)n & (NSLOT - 1));""",
"""      // ring index arithmetic on non-negative values: unsigned modulo (a mask when NSLOT is a power of two)
      const int n = n0 + st, slot = (int)((unsigned)n % NSLOT);"""))
# 8. run_w / run_wide: the staging tile must hold what this unit stages
E.append(("""  if (d.kind == 3) {
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc0, m0, T, lane);""",
"""  if (d.kind == 3) {
    static_assert(NV * 256 <= PART_BYTES, "run_w: the W13 staging tile holds a whole W2 token-tile stage");
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc0, m0, T, lane);"""))
E.append(("""  if (d.kind == 3) {
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc, (d.mt & (WMT - 1)) + warp, T, lane);""",
"""  if (d.kind == 3) {
    static_assert(NV * 128 <= PART_BYTES, "run_wide: the W13 staging tile holds half a W2 token-tile stage");
    // the partial-sum buffers are the staging tile: every one of them must be back from the reducer (posts na-4..na-1)
#pragma unroll
    for (int i = 1; i <= NPART; i++) {
      const int k = na - i;
      if (k >= 0) mbar_wait(bars_s + (4 * NSLOT + NPART + k % NPART) * 8, (k / NPART) & 1);
    }
    unsigned char* T = reinterpret_cast<unsigned char*>(part);
    epilogue_w13c<NV>(S, d, acc, (d.mt & (WMT - 1)) + warp, T, lane);"""))
# 9. consumer: defined B fragments in route-row builds (undefined ones stay live through the W loops: 16-m-tile spills)
E.append(("""      uint4 bq[8][2];
      int key_prev = -1, tok_prev = -2;""",
"""      uint4 bq[8][2];
      if constexpr (ROUTE_ROWS) {
        // load_b fills them before first use (key_prev = -1); left undefined, ptxas keeps their registers live
        // through the W loops, and the 16-m-tile 128-token loop spills
#pragma unroll
        for (int i = 0; i < 8; i++)
          bq[i][0] = bq[i][1] = make_uint4(0u, 0u, 0u, 0u);
      }
      int key_prev = -1, tok_prev = -2;"""))
# 10. consumer dispatch: route rows run 65-128 tokens through run_w
for nv in (80, 96, 112):
    E.append((f"""      case {nv}:
        run_wide<{nv}>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;""", f"""      case {nv}:
        if constexpr (ROUTE_ROWS)
          run_w<{nv}>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        else
          run_wide<{nv}>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;"""))
E.append(("""      default:
        run_wide<128>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;""", """      default:
        if constexpr (ROUTE_ROWS)
          run_w<128>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        else
          run_wide<128>(p, S, d, ring, ring_s, bars_s, n, warp, lane, part, na);
        break;"""))
for a, b in E:
    c = s.count(a)
    if c != 1:
        sys.exit(f"edit matches {c} times: {a[:80]!r}")
    s = s.replace(a, b)
open(dst, "w").write(s)
print(f"{len(E)} edits applied")
