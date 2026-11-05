"""Patch a CSC file (tools/patch_csc.py output) with CSCL: the loader warp, not the consumers, expands each A stage's
scale nibbles and patches its exceptions, in place, into the slot's 4 KB scale area ([granule][lane][4 B], the layout
the uncompressed A loop read); the consumers then read their scale words from shared memory as before and wait on a
per-slot "expanded" barrier (index 3 * NSLOT + slot, 32 loader arrivals) instead of the full barrier. The loader
arrives on the full barrier first (as before), waits for it (the stage landed), then expands: every lane loads its
64 B of nibbles and 8 B of the exception block into registers first (the expanded bytes overwrite both), writes
8 x 4 scale words, and patches its own entries (byte = 0xC0 + (E5off << 3) | mantissa kept in the nibble).
Measured motivation (H100, sub_csc_nop): the consumers' per-unit patch round trip cost 1.5-4% of A-shape time.
Exception block (256 B): u16 count, 14 B pad, then up to 120 u16 entries = stage position (12 bits:
granule * 128 + lane * 4 + byte) | E5off (3 bits) << 12.
usage: python tools/patch_cscl.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]
pre, post = full[:_a], full[_b:]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:200])
    src = src.replace(old, new)


def prep(old, new, cnt=1):
    global post
    n = post.count(old)
    assert n == cnt, (n, old[:200])
    post = post.replace(old, new)


rep("#ifdef NCW16\n#error \"CSC: 8 consumer warps x 4 granules\"\n#endif\n",
    "#ifdef NCW16\n#error \"CSC: 8 consumer warps x 4 granules\"\n#endif\n"
    "#ifndef CSCL\n#define CSCL 1  // the loader expands the scales (tools/patch_cscl.py)\n#endif\n")
# barriers: expanded[s] = 3 * NSLOT + s (32 loader lanes)
rep("      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);\n    }\n",
    "      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);\n"
    "#if defined(CSC) && CSCL\n      mbar_init(bars_s + (3 * NSLOT + s) * 8, 32);  // CSCL: scales expanded (every loader lane)\n#endif\n"
    "    }\n")
# loader: termination
rep("    if (d.kind == 0) {\n      mbar_arrive_lane0(bars_s + slot * 8, lane);\n",
    "    if (d.kind == 0) {\n      mbar_arrive_lane0(bars_s + slot * 8, lane);\n"
    "#if defined(CSC) && CSCL\n      mbar_arrive(bars_s + (3 * NSLOT + slot) * 8);  // (every lane)\n#endif\n")
# loader: expand after the A stage's own work
old_end = """          for (int q = 0; q < 16; q++) prefetch_l1(row + ((lane & 3) * 16 + q) * 128);
#endif
        }
      }
      continue;
    }
"""
new_end = """          for (int q = 0; q < 16; q++) prefetch_l1(row + ((lane & 3) * 16 + q) * 128);
#endif
        }
      }
#if defined(CSC) && CSCL
      csc_expand(bars_s, slot, n, lane);
#endif
      continue;
    }
"""
rep(old_end, new_end)
# the expansion routine (before the loader)
helper = r"""#if defined(CSC) && CSCL
// CSCL (loader warp): once stage n has landed in `slot`, its scale nibbles and exception entries become the 4 KB of
// E5M3 scale bytes ([granule][lane][4 B]) the A loop reads, in place; then every lane arrives on the slot's expanded
// barrier. All compressed bytes are read into registers before the first store (the expanded area overlaps them).
// Loader lane L takes consumer warp w = L / 4, lanes c0 = 8 (L % 4) .. c0 + 7: one 64-B load of their nibble words,
// two 16-B stores per granule of w.
__device__ __forceinline__ void csc_expand(uint32_t bars_s, int slot, int n, int lane) {
  mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // (spin: a suspend-hinted wait wakes later: bs1 +2% locally)
  unsigned char* st = smem_dyn() + RING_OFF + slot * STAGE + 32768;
  const uint4* src = reinterpret_cast<const uint4*>(st + lane * 64);
  const uint4 q0 = src[0], q1 = src[1], q2 = src[2], q3 = src[3];  // consumer lanes c0 .. c0 + 7: (A, B) words each
  const uint2 ex = *reinterpret_cast<const uint2*>(st + 2048 + lane * 8);  // entries 4 lane - 8 .. (header: lanes 0-1)
  const int cnt = __shfl_sync(0xffffffffu, (int)(ex.x & 0xFFFFu), 0);
  __syncwarp();
  const uint32_t A[8] = {q0.x, q0.z, q1.x, q1.z, q2.x, q2.z, q3.x, q3.z};
  const uint32_t B[8] = {q0.y, q0.w, q1.y, q1.w, q2.y, q2.w, q3.y, q3.w};
  const int w = lane >> 2, c0 = (lane & 3) * 8;
  uint4* dst = reinterpret_cast<uint4*>(st);
  auto lo = [](uint32_t v) { return (v & 0x0F0F0F0Fu) | 0xE0E0E0E0u; };
  auto hi = [](uint32_t v) { return ((v >> 4) & 0x0F0F0F0Fu) | 0xE0E0E0E0u; };
  // granule 4 w + g' row: words [(4 w + g') * 32 + c0 .. + 7] = two uint4
  dst[((4 * w + 0) * 32 + c0) / 4] = make_uint4(lo(A[0]), lo(A[1]), lo(A[2]), lo(A[3]));
  dst[((4 * w + 0) * 32 + c0) / 4 + 1] = make_uint4(lo(A[4]), lo(A[5]), lo(A[6]), lo(A[7]));
  dst[((4 * w + 1) * 32 + c0) / 4] = make_uint4(hi(A[0]), hi(A[1]), hi(A[2]), hi(A[3]));
  dst[((4 * w + 1) * 32 + c0) / 4 + 1] = make_uint4(hi(A[4]), hi(A[5]), hi(A[6]), hi(A[7]));
  dst[((4 * w + 2) * 32 + c0) / 4] = make_uint4(lo(B[0]), lo(B[1]), lo(B[2]), lo(B[3]));
  dst[((4 * w + 2) * 32 + c0) / 4 + 1] = make_uint4(lo(B[4]), lo(B[5]), lo(B[6]), lo(B[7]));
  dst[((4 * w + 3) * 32 + c0) / 4] = make_uint4(hi(B[0]), hi(B[1]), hi(B[2]), hi(B[3]));
  dst[((4 * w + 3) * 32 + c0) / 4 + 1] = make_uint4(hi(B[4]), hi(B[5]), hi(B[6]), hi(B[7]));
  __syncwarp();
  if (lane >= 2) {
    const uint32_t e4[4] = {ex.x & 0xFFFFu, ex.x >> 16, ex.y & 0xFFFFu, ex.y >> 16};
    unsigned char old[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) old[k] = (4 * lane - 8 + k < cnt) ? st[e4[k] & 4095u] : 0;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (4 * lane - 8 + k < cnt) st[e4[k] & 4095u] = (unsigned char)(0xC0u + ((e4[k] >> 12) << 3) + (old[k] & 7u));
  }
  __syncwarp();
  mbar_arrive(bars_s + (3 * NSLOT + slot) * 8);  // (every lane: its own stores released)
}
#endif

"""
anchor = "__device__ void loader(const Params& p, Sched& S, const Desc* descs, uint32_t ring_s, uint32_t bars_s, int lane) {\n"
rep(anchor, helper + anchor)
# consumers: wait on the expanded barrier
rep("    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor\n",
    "#if defined(CSC) && CSCL\n    mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // CSCL: data, expanded scales, descriptor\n#else\n"
    "    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // data, the loader's arrival and the descriptor\n#endif\n")
rep("""#ifdef APROBE
        if (!(pok & 1))
#endif
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
""", """#ifdef APROBE
        if (!(pok & 1))
#endif
#if defined(CSC) && CSCL
        mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);
#else
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#endif
""")
# the A loop reads its scale words from the expanded area
rep("    const unsigned char* gr = piece + G * 1024;\n    const uint32_t sw = sel4(csv, G);\n",
    "    const unsigned char* gr = piece + G * 1024;\n"
    "#if CSCL\n    const uint32_t sw = *reinterpret_cast<const uint32_t*>(st_smem + 32768 + (warp * GPW + G) * 128 + lane * 4);\n"
    "#else\n    const uint32_t sw = sel4(csv, G);\n#endif\n")
rep("""        stage_mma_c(ring + slot * STAGE, warp, lane, bq, acc,
                    csc_scales(ring + slot * STAGE, const_cast<unsigned char*>(ring) - RING_OFF + CSC_OFF + warp * 512, warp, lane));
""", """#if CSCL
        stage_mma_c(ring + slot * STAGE, warp, lane, bq, acc, make_uint4(0u, 0u, 0u, 0u));
#else
        stage_mma_c(ring + slot * STAGE, warp, lane, bq, acc,
                    csc_scales(ring + slot * STAGE, const_cast<unsigned char*>(ring) - RING_OFF + CSC_OFF + warp * 512, warp, lane));
#endif
""")
# python: stage-global exception entries (u16 count, entries from byte 16)
prep("    ent = (lane * 16 + g * 4 + k) | ((sb - 0xC0) << 9)\n",
     "    wv = torch.arange(8, device=dev).view(1, 8, 1, 1, 1)\n"
     "    ent = ((4 * wv + g) * 128 + lane * 4 + k) | (((sb >> 3) - 24) << 12)  # CSCL: stage position | E5 - 24\n")
prep("    excb[:, :9] = starts.clamp(max=255).to(torch.uint8)\n",
     "    excb[:, 0] = (tot.clamp(max=CSC_CAP) & 255).to(torch.uint8)\n    excb[:, 1] = (tot.clamp(max=CSC_CAP) >> 8).to(torch.uint8)\n")
# the full barrier becomes a pure "landed" barrier (the producer's or thread 0's expect_tx arrival only): the loader
# no longer arrives on it (it waits on it), so the producer's DEPTHF cap and the expansion are not coupled
rep("      mbar_init(bars_s + s * 8, 2);  // producer (weights) + loader (token tile, or a plain arrival)\n",
    "#if defined(CSC) && CSCL\n      mbar_init(bars_s + s * 8, 1);  // CSCL: the weights' expect_tx arrival only (landed)\n#else\n"
    "      mbar_init(bars_s + s * 8, 2);  // producer (weights) + loader (token tile, or a plain arrival)\n#endif\n")
import re as _re
n_ea = 0
for pat in ("#ifdef EARLYARR\n          mbar_arrive(bars_s);  // the loader's arrival too: its first iteration runs cold, behind the in-flight weights\n#endif\n",
            "#ifdef EARLYARR\n      mbar_arrive(bars_s);\n#endif\n",
            "#ifdef EARLYARR\n          mbar_arrive(bars_s);\n#endif\n",
            "#ifdef EARLYARR\n            mbar_arrive(bars_s + 8);\n#endif\n",
            "#ifdef EARLYARR\n        mbar_arrive(bars_s);\n#endif\n",
            "#ifdef EARLYARR\n          mbar_arrive(bars_s + 8);\n#endif\n"):
    c = src.count(pat)
    n_ea += c
    src = src.replace(pat, pat.replace("#ifdef EARLYARR\n", "#if defined(EARLYARR) && !(defined(CSC) && CSCL)\n"))
assert n_ea == 8, n_ea
rep("    if (d.kind == 0) {\n      mbar_arrive_lane0(bars_s + slot * 8, lane);\n#if defined(CSC) && CSCL\n",
    "    if (d.kind == 0) {\n#if !(defined(CSC) && CSCL)\n      mbar_arrive_lane0(bars_s + slot * 8, lane);\n#endif\n#if defined(CSC) && CSCL\n")
rep("""#ifdef EARLYARR
      if (n >= S.first)  // thread 0 made both arrivals of the slots it requested right after the routing
#endif
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows for the consumer warps (8 x 512-wide slices)
""", """#if !(defined(CSC) && CSCL)
#ifdef EARLYARR
      if (n >= S.first)  // thread 0 made both arrivals of the slots it requested right after the routing
#endif
      mbar_arrive_lane0(bars_s + slot * 8, lane);
#endif
      const int key = (d.kind << 24) | (d.e << 16) | d.col0;
      if (key != key_prev) {  // warm L1 with the unit's token rows for the consumer warps (8 x 512-wide slices)
""", 2)
open(sys.argv[2], "w").write(pre + src + post)
print("patched ->", sys.argv[2])
