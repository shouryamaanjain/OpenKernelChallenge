"""APFW (A path): the helper warps of the grid prefetch this call's local inter rows into L2 (L2::evict_last) at the
helper's start, right after the routing: the W13 reducer writes each row 16 B at a time (8 features of a unit), and
after the judge's L2 flush the rows (restored to sentinels by the previous call) sit in DRAM, so the first partial-
sector store / B load of each line waits for a DRAM fill behind the weight stream. (zbuf rows are written in whole
32-B sectors: not prefetched.) Same mechanism as D1K's D1_PFW. Default off = unchanged.
usage: python tools/patch_apfw.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
END = src.index('_D1K_CUDA = r"""')


def rep(a, b, n=1):
    global src
    head, tail = src[:END], src[END:]
    assert head.count(a) == n, (a[:80], head.count(a))
    src = head.replace(a, b) + tail


rep("""  if (blockIdx.x == 0 && lane == 0) p.ctrl[C_PREVN + c] = npairs;
  const int np2 = ld_relaxed(p.ctrl + C_PREVN + c2);""", """  if (blockIdx.x == 0 && lane == 0) p.ctrl[C_PREVN + c] = npairs;
#ifdef APFW
  // APFW: this call's local inter rows (64 lines of 128 B each) into L2 before the W13 reducers write them
  for (int i = blockIdx.x * 32 + lane; i < npairs * 64; i += gridDim.x * 32) {
    if (S.eid[i >> 6] < NEXP)
      asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(reinterpret_cast<const char*>(p.inter + S.coff + (size_t)(i >> 6) * HD) + (i & 63) * 128));
  }
#endif
  const int np2 = ld_relaxed(p.ctrl + C_PREVN + c2);""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
