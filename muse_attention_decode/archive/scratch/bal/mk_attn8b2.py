# attn8b2: attn8b with warp-uniform segment state (lane-0 broadcasts) in registers instead of volatile smem reads
import sys
src = open(sys.argv[1]).read()
TWO = "auto tile = [&]" in src
def rep(a, b, cnt=1):
    global src
    n = src.count(a)
    assert n == cnt, (n, a[:100])
    src = src.replace(a, b)
rep("  const int ntiles = ntA + ntB;\n", """  // every warp computed the same values: broadcast from lane 0 so that ptxas keeps them warp-uniform (uniform
  // registers and datapath for the loops' bounds, thresholds and descriptors; a non-uniform version runs ~17% slower)
  b = __shfl_sync(0xffffffffu, b, 0); s = __shfl_sync(0xffffffffu, s, 0); p0 = __shfl_sync(0xffffffffu, p0, 0);
  p1 = __shfl_sync(0xffffffffu, p1, 0); ntA = __shfl_sync(0xffffffffu, ntA, 0); bB = __shfl_sync(0xffffffffu, bB, 0);
  sB = __shfl_sync(0xffffffffu, sB, 0); p1B = __shfl_sync(0xffffffffu, p1B, 0); ntB = __shfl_sync(0xffffffffu, ntB, 0);
  expA = __shfl_sync(0xffffffffu, expA, 0); expB = __shfl_sync(0xffffffffu, expB, 0);
  firstA = __shfl_sync(0xffffffffu, (int)firstA, 0) != 0;
  const int ntiles = ntA + ntB;
""")
rep("""  auto tbase = [&](int tl) { const int na = vseg[4]; return tl < na ? vseg[2] + tl * TILE : (tl - na) * TILE; };
  auto tlen = [&](int tl) { return tl < vseg[4] ? vseg[1] : vseg[6]; };
  auto tend = [&](int tl) { return tl < vseg[4] ? vseg[3] : vseg[7]; };
  auto tptab = [&](int tl) { return p.page_table + (size_t)(tl < vseg[4] ? vseg[0] : vseg[5]) * p.max_pages; };
  auto tnew = [&](int tl) { return tl < vseg[4] ? newkv : newkvB; };""",
"""  auto tbase = [&](int tl) { return tl < ntA ? p0 + tl * TILE : (tl - ntA) * TILE; };
  auto tlen = [&](int tl) { return tl < ntA ? s : sB; };
  auto tend = [&](int tl) { return tl < ntA ? p1 : p1B; };
  auto tptab = [&](int tl) { return tl < ntA ? ptab : ptabB; };
  auto tnew = [&](int tl) { return tl < ntA ? newkv : newkvB; };
  const int nfastA = (p.page_shift == 0) ? max(0, min(min(s, maxpos), p1) - p0) / TILE : 0;
  const int fastBend = ntA + ((p.page_shift == 0 && bB >= 0) ? max(0, min(min(sB, maxpos), p1B)) / TILE : 0);
  const int it_maskA = max(0, min(p1, s + 1) - p0) / TILE, it_maskB = ntA + min(p1B, sB + 1) / TILE;""")
rep("""    if (vseg[3] > vseg[1] || (vseg[5] >= 0 && vseg[7] > vseg[6])) {   // the new rows of the tiles gathered before the prologue produced them""",
    """    if (has_new || has_newB) {   // the new rows of the tiles gathered before the prologue produced them""")
rep("""      int flim = vseg[8];                                     // tiles below flim are fast (raised on entering segment B)
      const int ntA_ = vseg[4];""",
    """      int flim = nfastA;                                      // tiles below flim are fast (raised on entering segment B)
      const int ntA_ = ntA;""")
rep("""        if (!fastl && tl >= ntA_) { flim = max(flim, vseg[9]); fastl = tl < flim; }""",
    """        if (!fastl && tl >= ntA_) { flim = max(flim, fastBend); fastl = tl < flim; }""")
rep("""    int fB;
    {
      const int na = vseg[4];
      fB = vseg[5] >= 0 ? na + (((na ^ par) & 1) ? 1 : 0) : 0x7fffffff;
    }""", """    const int fB = bB >= 0 ? ntA + (((ntA ^ par) & 1) ? 1 : 0) : 0x7fffffff;""")
rep("""          float* ga = p.gpart + ((size_t)vseg[0] * ROWS + row) * PSTR;""", """          float* ga = p.gpart + ((size_t)b * ROWS + row) * PSTR;""")
rep("""          if (arrive_last(p.counter + vseg[0], vseg[12])) sbal[1] = 1;""", """          if (arrive_last(p.counter + b, expA)) sbal[1] = 1;""")
if not TWO:
  rep("""    const int mlo = vseg[10], mhi = vseg[11] < ntiles ? ntiles : vseg[4];""",
    """    const int mlo = it_maskA, mhi = it_maskB < ntiles ? ntiles : ntA;""")
  rep("""      if (it >= mlo && it < mhi && (it < vseg[4] ? it >= vseg[10] : it >= vseg[11])) {   // masked keys -> f16 -inf
        const bool inB = it >= vseg[4];
        const int pos0 = tbase(it);
        const int pp0 = inB ? 0 : vseg[2], pp1 = inB ? vseg[7] : vseg[3], ss = inB ? vseg[6] : vseg[1];""",
    """      if (it >= mlo && it < mhi && (it < ntA ? it >= it_maskA : it >= it_maskB)) {   // masked keys -> f16 -inf
        const bool inB = it >= ntA;
        const int pos0 = tbase(it);
        const int pp0 = inB ? 0 : p0, pp1 = inB ? p1B : p1, ss = inB ? sB : s;""")
else:
  rep("""    const int endA = min(fB, ntiles), mA = vseg[10], mB = vseg[11];""", """    const int endA = min(fB, ntiles), mA = it_maskA, mB = it_maskB;""")
  rep("""      if (it >= it_mask && (it < vseg[4] ? it >= vseg[10] : it >= vseg[11])) {   // masked keys -> f16 -inf
        const bool inB = it >= vseg[4];
        const int pos0 = tbase(it);
        const int pp0 = inB ? 0 : vseg[2], pp1 = inB ? vseg[7] : vseg[3], ss = inB ? vseg[6] : vseg[1];""",
      """      if (it >= it_mask && (it < ntA ? it >= it_maskA : it >= it_maskB)) {   // masked keys -> f16 -inf
        const bool inB = it >= ntA;
        const int pos0 = tbase(it);
        const int pp0 = inB ? 0 : p0, pp1 = inB ? p1B : p1, ss = inB ? sB : s;""")
rep("""      float* ga = p.gpart + ((size_t)(vseg[5] >= 0 ? vseg[5] : vseg[0]) * ROWS + row) * PSTR;""",
    """      float* ga = p.gpart + ((size_t)bF * ROWS + row) * PSTR;""")
rep("""  if (tid == 0) s_flag[0] = vseg[5] >= 0 ? arrive_last(p.counter + vseg[5], vseg[13]) : arrive_last(p.counter + vseg[0], vseg[12]);""",
    """  if (tid == 0) s_flag[0] = arrive_last(p.counter + bF, expF);""")
rep("""  const int bx = fi == 0 ? (vseg[5] >= 0 ? vseg[5] : vseg[0]) : vseg[0];""", """  const int bx = fi == 0 ? bF : b;""")
assert "vseg[" not in src.split("volatile int* vseg")[1].split("if (tid == 512)")[1].split("vseg[13] = expB;")[1], "vseg left after init"
open(sys.argv[2], "w").write(src)
print("ok")
