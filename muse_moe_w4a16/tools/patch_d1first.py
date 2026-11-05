"""D1_FIRSTSPLIT (D1K): the CTA's first unit goes out as NCW per-warp pieces (GPW granules each, 4.6 KB), each on its
own mbarrier, so every consumer warp starts as soon as ITS slice has landed instead of after the whole 36 KB unit (the
start-up burst lands the first units at ~2.7 us on the H200; D1K is partly consumer-bound: NOMMA +14%). Slot 0's full
barrier still completes its phase 0 (a plain arrive at issue) so every later use keeps its parity. Default off.
usage: python tools/patch_d1first.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()


def rep(a, b, n=1):
    global src
    assert src.count(a) == n, (a[:80], src.count(a))
    src = src.replace(a, b)


rep("""constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8;""",
    """#ifndef D1_FIRSTSPLIT
#define D1_FIRSTSPLIT 0  // the first D1_FIRSTSPLIT units as NCW per-warp pieces on own barriers (patch_d1first.py)
#endif
constexpr int MISC_OFF = BAR_OFF + 2 * NSLOT * 8 + 2 * NPART * 8 + D1_FIRSTSPLIT * NCW * 8;""")
rep("""  const uint32_t bfull = bars, bempty = bars + NSLOT * 8;""",
    """  const uint32_t bfull = bars, bempty = bars + NSLOT * 8;
  const uint32_t bfirst = bars + (2 * NSLOT + 2 * NPART) * 8;  // D1_FIRSTSPLIT: the first unit's per-warp pieces
  (void)bfirst;""")
rep("""    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bfull + s * 8, 1);
      mbar_init(bempty + s * 8, NCW);
    }""", """    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bfull + s * 8, 1);
      mbar_init(bempty + s * 8, NCW);
    }
#if D1_FIRSTSPLIT
    for (int w = 0; w < D1_FIRSTSPLIT * NCW; w++) mbar_init(bfirst + w * 8, 1);
#endif""")
rep("""        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);""",
    """#if D1_FIRSTSPLIT
        if (n < D1_FIRSTSPLIT) {  // D1_FIRSTSPLIT: the first units as NCW per-warp pieces, each warp waits for its own
          for (int w = 0; w < NCW; w++) {
            mbar_expect_tx(bfirst + (n * NCW + w) * 8, GPW * GRAN);
            tma_load_ef(ring_s + slot * STAGE + w * GPW * GRAN, src + w * GPW * GRAN, GPW * GRAN, bfirst + (n * NCW + w) * 8, pol);
          }
          mbar_arrive(bfull + slot * 8);  // the slot's phase 0 completes now: its later uses keep their parity
        } else
#endif
        {
        mbar_expect_tx(bfull + slot * 8, TMA_B);
        tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
        }""")
rep("""#ifdef D1_CSUSP
      mbar_wait_s(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);  // suspended wait: no issue slots taken while waiting
#else
      mbar_wait(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
#endif""", """#if D1_FIRSTSPLIT
      if (n < D1_FIRSTSPLIT) mbar_wait(bfirst + (n * NCW + warp) * 8, 0u); else  // D1_FIRSTSPLIT: this warp's piece
#endif
#ifdef D1_CSUSP
      mbar_wait_s(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);  // suspended wait: no issue slots taken while waiting
#else
      mbar_wait(bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);
#endif""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
