"""Patch an A-path submission (sub_v176mp-style) with STAG2=<ns>: FASTD1's second early unit (slot 1) is requested by
the loader warp STAG2 ns after slot 0 instead of back to back, so every SM's slot 0 queues ahead of the slot-1 bytes
at the DRAM (the 132-SM start-up burst is 9.5 MB: back to back, slot 0 lands only ~3.5 us after its request). The loader
warp is idle there (x prefetch done, waiting for warp 0's schedule at the __syncthreads), so the delay costs nothing.
Without -DSTAG2 the build is unchanged.
usage: python tools/patch_stag2.py in.py out.py"""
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


rep("""  int early2;                    // FASTD1: slot 1's weights (and its loader arrival) requested at kernel start too
""", """  int early2;                    // FASTD1: slot 1's weights (and its loader arrival) requested at kernel start too
#ifdef STAG2
  int stag2, stag2_e, stag2_mt;  // STAG2: slot 1 left to the loader warp (expert, m-tile), requested STAG2 ns after slot 0
  unsigned long long stag2_t;
#endif
""")
# FASTD1 (IDXORD path, bs <= 8): record slot 1 instead of requesting it (the second FASTD1 copy, line ~4853)
rep("""        if (a1 > a0 + 1) {  // phase 0's second item: the next A unit of the same range (no W units at bs 1)
          const int u1 = a0 + 1, e1 = (int)__fns(lm, 0, u1 / NMT1 + 1), mt1 = u1 % NMT1;
          mbar_expect_tx(bars_s + 8, ASTG);
          tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)e1 * NMT1 + mt1) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
          mbar_arrive(bars_s + 8);
#endif
          S.early2 = 1;
        }""", """        if (a1 > a0 + 1) {  // phase 0's second item: the next A unit of the same range (no W units at bs 1)
          const int u1 = a0 + 1, e1 = (int)__fns(lm, 0, u1 / NMT1 + 1), mt1 = u1 % NMT1;
#ifdef STAG2
          S.stag2_e = e1;
          S.stag2_mt = mt1;
          S.stag2_t = gtime();
          S.stag2 = 1;
#else
          mbar_expect_tx(bars_s + 8, ASTG);
          tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)e1 * NMT1 + mt1) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
          mbar_arrive(bars_s + 8);
#endif
#endif
          S.early2 = 1;
        }""")
# the flag must start at 0: clear it where the kernel clears S.early (thread 0 before the routing), else in the block
assert src.count("S.early2 = 1;") == 2
# clear at kernel start: find the init of S.early2 = 0
n0 = src.count("S.early2 = 0;")
assert n0 >= 1, n0
src = src.replace("S.early2 = 0;", "S.early2 = 0;\n#ifdef STAG2\n    S.stag2 = 0;\n#endif\n", 1)
# the loader warp requests slot 1 after its x prefetch, before the __syncthreads that waits for warp 0's schedule
rep("""    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
    if (warp < NCW) {
      build_pairs7(S, p, warp, lane);""", """    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
#ifdef STAG2
    if (warp == W_LOAD && lane == 0 && *reinterpret_cast<volatile int*>(&S.stag2)) {
      const unsigned long long t1 = S.stag2_t + STAG2;
      while (gtime() < t1) {}
      mbar_expect_tx(bars_s + 8, ASTG);
      tma_load_ef(ring_s + STAGE, p.w1 + ((size_t)S.stag2_e * NMT1 + S.stag2_mt) * ASTG, ASTG, bars_s + 8, l2_evict_first());
#if defined(EARLYARR) && !(defined(CSC) && CSCL)
      mbar_arrive(bars_s + 8);
#endif
    }
#endif
    if (warp < NCW) {
      build_pairs7(S, p, warp, lane);""")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
