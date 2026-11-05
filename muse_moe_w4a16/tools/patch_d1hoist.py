"""D1_HOIST (D1K): each consumer warp loads its whole piece of the unit (GPW scale words + 2 GPW code vectors) into
registers before the decode/MMA chain (stage_load + stage_mma_reg, the D1_EARLY helpers) -- no protocol change: the slot
is still released after the math. usage: python tools/patch_d1hoist.py in.py out.py"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
# the helpers: compiled for D1_EARLY or D1_HOIST (only the first D1K occurrence is the helper block)
i = s.index("// D1_EARLY: the same MMA loop from this warp's piece of the stage")
j = s.rindex("#ifdef D1_EARLY", 0, i)
s = s[:j] + "#if defined(D1_EARLY) || defined(D1_HOIST)" + s[j + len("#ifdef D1_EARLY"):]
old = """#ifndef D1_NOMMA
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#else"""
assert s.count(old) == 1, s.count(old)
new = """#ifndef D1_NOMMA
#ifdef D1_HOIST
      {
        uint32_t hsw[GPW];
        uint4 hq4[GPW][2];
        stage_load(ring + slot * STAGE, warp, lane, hsw, hq4);
        stage_mma_reg(hsw, hq4, warp, bq, acc);
      }
#else
      stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#else"""
s = s.replace(old, new)
open(dst, 'w').write(s)
print('patched', dst)
