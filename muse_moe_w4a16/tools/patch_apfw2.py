"""APFW2 (A path): right after the routing, the helper warps of the grid prefetch this call's local zbuf rows (64 lines of
128 B each, one row per local (token, route) pair) into L2 with evict_last. The W2 epilogues write z in whole sectors,
but the combine (CTA t for token t) POLLS each of its routes' rows from the end of its own units on; after the judge's
flush an unwritten row sits in DRAM, so the poll's first load is a DRAM miss and the row's arrival is seen one round
trip later. Same idea as D1K's D1_PFW2. Default off = unchanged. usage: python tools/patch_apfw2.py in.py out.py"""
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
#ifdef APFW2
  // APFW2: this call's local zbuf rows (64 lines of 128 B each) into L2 before the combine polls them
  for (int i = blockIdx.x * 32 + lane; i < npairs * 64; i += gridDim.x * 32) {
    if (S.eid[i >> 6] < NEXP)
      asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(reinterpret_cast<const char*>(p.zbuf + S.coff + (size_t)(i >> 6) * HD) + (i & 63) * 128));
  }
#endif
  const int np2 = ld_relaxed(p.ctrl + C_PREVN + c2);""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
