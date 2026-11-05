"""D1_SUBFIRST (on top of tools/patch_d1sub.py's D1_SUB4): only each CTA's first D1_SUBFIRST units go out as four
sub-transfers (consumers start on a quarter of the unit instead of waiting ~2 us for the whole first 36 KB of the
start-up burst); every later unit is one 36 KB bulk copy on the slot's full barrier, consumed with the same interleaved
granule mapping without per-piece waits (no TMA-split cost in the steady state). Default 1.
usage: python tools/patch_d1subfirst.py in.py out.py   (in.py already has D1_SUB4)"""
import sys
full = open(sys.argv[1]).read()
key = '_D1K_CUDA = r"""'
_a = full.index(key) + len(key)
_b = full.index('"""', _a)
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef D1_SUBN\n#define D1_SUBN 4", "#ifndef D1_SUBFIRST\n#define D1_SUBFIRST 1  // units per CTA issued as sub-transfers (the rest: one copy)\n#endif\n#ifndef D1_SUBN\n#define D1_SUBN 4")
rep("""#ifdef D1_SUB4
          for (int h = 0; h < D1_SUBN - 1; h++) mbar_arrive(bars + SUB_OFF + (slot * 3 + h) * 8);
#endif""", """#ifdef D1_SUB4
          if (n < D1_SUBFIRST)
            for (int h = 0; h < D1_SUBN - 1; h++) mbar_arrive(bars + SUB_OFF + (slot * 3 + h) * 8);
#endif""")
rep("""#ifdef D1_SUB4
        // four sub-transfers, granule G of every consumer warp in sub-transfer G (two 4.5 KB copies each)
#pragma unroll
        for (int h = 0; h < D1_SUBN; h++) {""", """#ifdef D1_SUB4
        // four sub-transfers, granule G of every consumer warp in sub-transfer G (two 4.5 KB copies each)
        if (n >= D1_SUBFIRST) {
          mbar_expect_tx(bfull + slot * 8, TMA_B);
          tma_load_ef(ring_s + slot * STAGE, src, TMA_B, bfull + slot * 8, pol);
        } else
#pragma unroll
        for (int h = 0; h < D1_SUBN; h++) {""")
rep("""      mbar_wait(D1_SUBN > 1 ? bars + SUB_OFF + (slot * 3) * 8 : bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);  // sub-transfer 0 (the rest: stage_mma_sub)""",
    """      mbar_wait(D1_SUBN > 1 && n < D1_SUBFIRST ? bars + SUB_OFF + (slot * 3) * 8 : bfull + slot * 8, (uint32_t)(n / NSLOT) & 1u);  // sub-transfer 0 (the rest: stage_mma_sub)""")
rep("""                                              float (&acc)[4], uint32_t bsub, uint32_t bfull_slot, uint32_t par) {""",
    """                                              float (&acc)[4], uint32_t bsub, uint32_t bfull_slot, uint32_t par, bool waits) {""")
rep("""    if (G > 0 && G % (GPW / D1_SUBN) == 0) {""", """    if (waits && G > 0 && G % (GPW / D1_SUBN) == 0) {""")
rep("""      stage_mma_sub(ring + slot * STAGE, warp, lane, bq, acc, bars + SUB_OFF + (slot * 3) * 8, bfull + slot * 8,
                    (uint32_t)(n / NSLOT) & 1u);""", """      stage_mma_sub(ring + slot * STAGE, warp, lane, bq, acc, bars + SUB_OFF + (slot * 3) * 8, bfull + slot * 8,
                    (uint32_t)(n / NSLOT) & 1u, n < D1_SUBFIRST);""")
full = full[:_a] + src + full[_b:]
open(sys.argv[2], 'w').write(full)
print('patched', sys.argv[2])
