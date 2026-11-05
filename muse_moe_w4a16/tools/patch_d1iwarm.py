"""D1_IWARM (D1K): the consumer warps' unit loop starts with a DRY pass: the stage loop (stage_mma, through the real
call site, so the same code addresses) runs once on ring slot NSLOT - 1 (not written until unit NSLOT - 1) with zero
B fragments, right after the set-up barrier and before the routing / the first weight TMA, then x is loaded into the
B fragments. The first real unit then finds the stage loop's code in the SM's instruction caches instead of fetching it
from DRAM behind the in-flight weight bytes (cold i-fetch behind TMA bytes costs +2.5..+5 us on the H100; warm
replays of D1K were 0.86 us faster, scratch/icache_probe.py). The consumers wait for the routing only after their
units (the LEAN loop needs neither E nor par; the bfull waits order everything else).
Default off = unchanged. usage: python tools/patch_d1iwarm.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
K0 = src.index('_D1K_CUDA = r"""')
K1 = src.index('"""', K0 + 20)


def rep(a, b):
    global src, K1
    k = src.find(a, K0)
    assert K0 <= k < K1, (a[:80], k)
    assert src.find(a, k + 1, K1) < 0, ("not unique", a[:80])
    src = src[:k] + b + src[k + len(a):]
    K1 = src.index('"""', K0 + 20)


# Misc: a field the dry pass may (never) write, so the compiler keeps it
rep("  int pq[NPART];  // the unit (queue index; -1 = end) whose partial sums sit in partial buffer b\n",
    "  int pq[NPART];  // the unit (queue index; -1 = end) whose partial sums sit in partial buffer b\n"
    "#ifdef D1_IWARM\n  int dummy;  // D1_IWARM: written only if the dry pass produced a (never produced) NaN payload\n#endif\n")
# entry: no x loads yet (zero B fragments for the dry pass)
rep("""    const uint4* src = reinterpret_cast<const uint4*>(p.x + kbase);
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = g == 0 ? __ldg(src + j * 8) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = g == 0 ? __ldg(src + j * 8 + 1) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (tid == 0) {
    TR(0);""", """#ifdef D1_IWARM
#pragma unroll
    for (int j = 0; j < JPW; j++) { bq[j][0] = make_uint4(0u, 0u, 0u, 0u); bq[j][1] = make_uint4(0u, 0u, 0u, 0u); }
#else
    const uint4* src = reinterpret_cast<const uint4*>(p.x + kbase);
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      bq[j][0] = g == 0 ? __ldg(src + j * 8) : make_uint4(0u, 0u, 0u, 0u);
      bq[j][1] = g == 0 ? __ldg(src + j * 8 + 1) : make_uint4(0u, 0u, 0u, 0u);
    }
#endif
  }
  if (tid == 0) {
    TR(0);""")
# consumer branch head: no routing wait before the units
rep("""    // consumer warps: phase 0's B fragments (x[0]) are in flight since entry; then the units
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;""", """    // consumer warps: phase 0's B fragments (x[0]) are in flight since entry; then the units
#ifdef D1_IWARM
#if !defined(D1_LEAN) || defined(D1_PAIR) || defined(D1_EARLY) || defined(D1_PROF) || defined(D1_NOMMA)
#error "D1_IWARM: production flag set only (LEAN; no PAIR / EARLY / PROF / NOMMA)"
#endif
    int E = 0, par = 0;  // (read after the units: the LEAN unit loop needs neither)
    bool dryw = true;    // D1_IWARM: the unit loop's first pass is dry
#else
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);
    const int E = M.E, par = M.par;
#endif""")
# loop head: the dry pass skips the wait / descriptor / B switch
rep("""#pragma unroll 1
    for (;; n += NPP) {
      const int slot = n % NSLOT;
#ifdef D1_PROF
      long long pc0 = clock64();
#endif""", """#pragma unroll 1
    for (;; n += NPP) {
#ifdef D1_IWARM
      const int slot = dryw ? NSLOT - 1 : n % NSLOT;
      int q = 0;
      if (!dryw) {
#else
      const int slot = n % NSLOT;
#endif
#ifdef D1_PROF
      long long pc0 = clock64();
#endif""")
rep("""      const int q = qd & 0x07ffffff;  // (D1_PAIR: the item's first unit)""",
    """#ifdef D1_IWARM
      q = qd & 0x07ffffff;
#else
      const int q = qd & 0x07ffffff;  // (D1_PAIR: the item's first unit)
#endif""")
rep("""#ifdef D1_PROF
      long long pc2 = clock64();
      pb_t += pc2 - pc1;
#endif
      float acc[4] = {0.f, 0.f, 0.f, 0.f};""", """#ifdef D1_PROF
      long long pc2 = clock64();
      pb_t += pc2 - pc1;
#endif
#ifdef D1_IWARM
      }  // (!dryw)
#endif
      float acc[4] = {0.f, 0.f, 0.f, 0.f};""")
# after the MMAs: the dry pass loads x, then restarts the loop at unit 0
rep("""#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else
      // TIMING ONLY (wrong results, never submit): the decode + MMA skipped (bound on consumer-speed levers)
      acc[0] = (float)ring[slot * STAGE + lane];
#endif""", """#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else
      // TIMING ONLY (wrong results, never submit): the decode + MMA skipped (bound on consumer-speed levers)
      acc[0] = (float)ring[slot * STAGE + lane];
#endif
#ifdef D1_IWARM
      if (dryw) {
        dryw = false;
        n -= NPP;
        if (__float_as_uint(acc[0]) == 0x7fbadbadu) M.dummy = 1;  // (never: keeps the dry pass)
        const uint4* xsrc = reinterpret_cast<const uint4*>(p.x + kbase);
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq[j][0] = g == 0 ? __ldg(xsrc + j * 8) : make_uint4(0u, 0u, 0u, 0u);
          bq[j][1] = g == 0 ? __ldg(xsrc + j * 8 + 1) : make_uint4(0u, 0u, 0u, 0u);
        }
        continue;
      }
#endif""")
# after the units: the routing values for the end code
rep("""    n /= NPP;  // (D1_PAIR: the partial buffers count items)""",
    """#ifdef D1_IWARM
    while (!ld_acquire_cta(&M.routed)) __nanosleep(32);  // (set long before the first unit landed)
    E = M.E; par = M.par;
#endif
    n /= NPP;  // (D1_PAIR: the partial buffers count items)""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
