"""Patch an A-path submission (sub_v180f-style) with A16R for the MPASS (bs <= 32) build: an expert with 9-16 tokens
is ONE schedule entry (columns col0 .. col0 + 15) instead of two 8-column passes. Its units decode every weight word
once and issue two mma.sync per word (columns 0-7 from bq, columns 8-15 from a second register set bq2: the consumer
has 224 registers and uses ~121), then post two 8-column halves (the reducer, completion counts and epilogues already
handle per-half posts: S.nche stays ceil(tokens / 8)). Under the H200 emulation a second MPASS pass costs a full pass
of compute (+9.7 us at bs 32 for one 12-token expert); an A16 unit costs ~1.3-1.4x an A8 unit instead of 2x.
Entries: ceil(tokens / 16) per expert (the last one 8 columns or fewer when tokens % 16 is 1-8). MPL2's evict_normal
only for experts that still have several entries (> 16 tokens). Without -DA16R the build is unchanged.
usage: python tools/patch_a16r.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:200])
    src = src.replace(old, new)


# --- schedule: entries of up to 16 columns ---------------------------------------------------------------------------
rep("""    const int ve = lane < n_active ? S.order[lane] : 0;
    const int vp = lane < n_active ? (S.cnt[ve] + 7) >> 3 : 0;""", """    const int ve = lane < n_active ? S.order[lane] : 0;
#ifdef A16R
    const int vp = lane < n_active ? (S.cnt[ve] + 15) >> 4 : 0;  // A16R: entries of up to 16 columns
#else
    const int vp = lane < n_active ? (S.cnt[ve] + 7) >> 3 : 0;
#endif""")
rep("""    for (int q = 0; q < vp; q++) {
      S.vord[vinc - vp + q] = (unsigned char)ve;
      S.vcol[vinc - vp + q] = (unsigned char)(8 * q);
    }""", """    for (int q = 0; q < vp; q++) {
      S.vord[vinc - vp + q] = (unsigned char)ve;
#ifdef A16R
      S.vcol[vinc - vp + q] = (unsigned char)(16 * q);
#else
      S.vcol[vinc - vp + q] = (unsigned char)(8 * q);
#endif
    }""")
# descriptors (static items and pool units)
rep("""#ifdef MPASS
    d.col0 = S.vcol[oa];
    d.ncols = min(8, S.cnt[e] - d.col0);
#else""", """#ifdef MPASS
    d.col0 = S.vcol[oa];
#ifdef A16R
    d.ncols = min(16, S.cnt[e] - d.col0);
#else
    d.ncols = min(8, S.cnt[e] - d.col0);
#endif
#else""")
rep("""#ifdef MPASS
  d.col0 = S.vcol[oa];
  d.ncols = min(8, S.cnt[e] - d.col0);
#else""", """#ifdef MPASS
  d.col0 = S.vcol[oa];
#ifdef A16R
  d.ncols = min(16, S.cnt[e] - d.col0);
#else
  d.ncols = min(8, S.cnt[e] - d.col0);
#endif
#else""")
# MPL2: another pass of the same weights exists only for experts with more than one entry
rep("""        tma_load_ef(dst, base, ASTG, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);""",
    """#ifdef A16R
        tma_load_ef(dst, base, ASTG, full, S.cnt[d.e] > 16 ? l2_evict_normal() : pol);
#else
        tma_load_ef(dst, base, ASTG, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#endif""")
# post_half: also for A16R
rep("""#ifdef A16S
// post one 8-column half of an A16 unit (columns col0 .. col0 + ncols - 1)""", """#if defined(A16S) || defined(A16R)
// post one 8-column half of an A16 unit (columns col0 .. col0 + ncols - 1)""")
rep("""  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}

// columns 8 .. ncols-1 of an A16 run into this warp's B16 tile""", """  __syncwarp();
  if (lane == 0) mbar_arrive_release(pfull);
}
#endif
#ifdef A16S

// columns 8 .. ncols-1 of an A16 run into this warp's B16 tile""")
# stage_mma16r: one decode per word, two mma.sync (columns 0-7: bq, columns 8-15: bq2)
rep("""#ifdef CSC
// CSC: codes contiguous per granule (1 KB), this lane's scale word of granule G = sel4(csv, G)""", """#ifdef A16R
// A16R: the stage_mma loop for 16 columns: every word decoded once, two mma.sync (bq: columns 0-7, bq2: 8-15)
__device__ __forceinline__ void stage_mma16r(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                             const uint4 (&bq2)[8][2], float (&acc)[4], float (&acc1)[4]) {
  const unsigned char* piece = st_smem + warp * GPW * GRAN;
  float acc2[4] = {0.f, 0.f, 0.f, 0.f}, acc3[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t k16 = 16u + ((uint32_t)warp >> 8);  // (opaque 16)
#pragma unroll
  for (int G = 0; G < GPW; G++) {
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
        const uint4& c = bq2[j][s >> 1];
        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
        mma16816((s & 1) ? acc3 : acc1, a0, a1, a2, a3, (s & 1) ? c.z : c.x, (s & 1) ? c.w : c.y);
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; k++) {
    acc[k] += acc2[k];
    acc1[k] += acc3[k];
  }
}
#endif

#ifdef CSC
// CSC: codes contiguous per granule (1 KB), this lane's scale word of granule G = sel4(csv, G)""")
# consumer: second B register set
rep("""      uint4 bq[8][2];
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif""", """      uint4 bq[8][2];
#ifdef A16R
      uint4 bq2[8][2];  // columns 8-15 of an A16 unit
#endif
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif""")
# consumer: B load for 16 columns (no x-row reuse shortcut for A16 units)
rep("""          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#ifdef A16S
#ifndef DBG_NOFILL""", """#ifdef A16R
          if (d.ncols > 8) {
            // A16 unit: both column halves (no reuse shortcut: the token check covers columns 0-7 only)
            load_b(p, S, d, warp, lane, bq);
            Desc d2 = d;
            d2.col0 = d.col0 + 8;
            d2.ncols = d.ncols - 8;
            load_b(p, S, d2, warp, lane, bq2);
          } else
#endif
          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#ifdef A16S
#ifndef DBG_NOFILL""")
# consumer: the A16 unit's MMA and its two posts
rep("""#ifdef A16S
        if (d.ncols > 8) {  // an A16 unit: two 8-column halves, two posts""", """#ifdef A16R
        if (d.ncols > 8) {  // an A16 unit: two 8-column halves, two posts
          float acc1[4] = {0.f, 0.f, 0.f, 0.f};
          stage_mma16r(ring + slot * STAGE, warp, lane, bq, bq2, acc, acc1);
          mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
          post_half(S, part, bars_s, na++, d, d.col0, 8, acc, warp, lane);
          post_half(S, part, bars_s, na++, d, d.col0 + 8, d.ncols - 8, acc1, warp, lane);
          goto unit_done;
        }
#endif
#ifdef A16S
        if (d.ncols > 8) {  // an A16 unit: two 8-column halves, two posts""")
rep("""#ifdef A16S
      unit_done:;  // (A16 units join here; A16S builds do not support MOE_WS / MOE_IT2)
#endif""", """#if defined(A16S) || defined(A16R)
      unit_done:;  // (A16 units join here; A16S builds do not support MOE_WS / MOE_IT2)
#endif""")
out = full[:_a] + src + full[_b:]
# the MPASS (bs <= 32) build gets the flag
old = '''    return ["-DDBG_NOW", "-DEARLYARR"] + x + c if b == 8 else ["-DDBG_NOW", "-DMPASS", "-DEARLYARR"] + x + c if b else ["-DWCE"]'''
assert old in out
out = out.replace(old, '''    return ["-DDBG_NOW", "-DEARLYARR"] + x + c if b == 8 else ["-DDBG_NOW", "-DMPASS", "-DEARLYARR", "-DA16R"] + x + c if b else ["-DWCE"]''')
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
