"""Add A-unit cycle breakdown (MOE_AB) to a submission copy: python tools/add_abrk.py in.py out.py
Per consumer warp: cycles waiting for the slot (A units), in load_b, in stage_mma, in post, and A-unit count."""
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:80])
    s = s.replace(a, b)
rep("constexpr int NBARS =", """#ifdef MOE_AB
__device__ long long g_ab[132 * 8 * 6];
#define AB_T(v) const long long v = clock64()
#else
#define AB_T(v)
#endif
constexpr int NBARS =""")
# accumulators at consumer start
rep("""  int n = 0, na = 0, nw13 = 0;""", """  int n = 0, na = 0, nw13 = 0;
#ifdef MOE_AB
  long long ab_wait = 0, ab_lb = 0, ab_mma = 0, ab_post = 0, ab_units = 0;
#endif""")
# load_b
m = re.search(r"\n(\s*)if \(key != key_prev\) \{\n", s)
assert m
ind = m.group(1)
blk_start = m.start() + 1
# find the end of this if-block: the line '<ind>}\n' after blk_start
end = s.index("\n" + ind + "}\n", blk_start) + len("\n" + ind + "}\n")
blk = s[blk_start:end]
s = s[:blk_start] + ind + "AB_T(ab0);\n" + blk + ind + "AB_T(ab1);\n#ifdef MOE_AB\n" + ind + "ab_lb += ab1 - ab0;\n#endif\n" + s[end:]
rep("""        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);""", """        AB_T(ab2);
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
        AB_T(ab3);
#ifdef MOE_AB
        ab_mma += ab3 - ab2;
        ab_units++;
#endif""")
rep("""        post(S, part, bars_s, na++, d, acc, warp, lane);""", """        AB_T(ab4);
        post(S, part, bars_s, na++, d, acc, warp, lane);
        AB_T(ab5);
#ifdef MOE_AB
        ab_post += ab5 - ab4;
#endif""")
# inner wait for the next slot (the one inside the A run)
pat = """        n++;
        slot = n % NSLOT;
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);"""
rep(pat, """        n++;
        slot = n % NSLOT;
        AB_T(ab6);
        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        AB_T(ab7);
#ifdef MOE_AB
        ab_wait += ab7 - ab6;
#endif""")
# dump at consumer end (before the stop marker)
rep("""  // stop marker for the reducer""", """#ifdef MOE_AB
  if (lane == 0) {
    long long* g = g_ab + (blockIdx.x * 8 + warp) * 6;
    g[0] = ab_wait; g[1] = ab_lb; g[2] = ab_mma; g[3] = ab_post; g[4] = ab_units;
  }
#endif
  // stop marker for the reducer""")
s = re.sub(r'load_inline\("muse_moe_(\w+)"', r'load_inline("muse_moe_\1_ab"', s)
open(dst, 'w').write(s)
print('wrote', dst)
