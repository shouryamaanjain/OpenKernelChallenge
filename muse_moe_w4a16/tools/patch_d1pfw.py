"""D1_PFW (D1K): right after the routing, the aux warps of the grid prefetch this call's partial-write targets into L2
(L2::evict_last): the inter rows of the call's routes (written 16 B at a time by the W13 reducers, polled by the
aux warps as phase-1 B) and the ssp segments of every replica (written 4 B at a time by the W2 reducers, polled by the
combine). After the judge's L2 flush these lines sit in DRAM (the previous call restored them), so every partial-sector
store / first poll of them needs a DRAM fill that queues behind the weight stream; prefetched, the stores merge in L2.
(zbuf rows are written in whole 32-B sectors and the out row in 64 B pieces: not prefetched.)
Default off = unchanged. usage: python tools/patch_d1pfw.py in.py out.py"""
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


rep("""    // (1 + w): the W2 epilogues' partial sums of squares and the combine read it from shared memory
""", """#ifdef D1_PFW
    // D1_PFW: this call's partial-write targets into L2 (one 128-B line per lane-step over the grid): the E inter rows
    // (64 lines each) and the SSPR x E ssp segments (8 lines each)
    {
      const int ni = E * 64, ns = D1_SSPR * E * 8;
      for (int i = b * 32 + lane; i < ni + ns; i += G * 32) {
        const char* a;
        if (i < ni) {
          a = reinterpret_cast<const char*>(p.inter + (size_t)(par * 8 + M.slot[i >> 6]) * HD) + (i & 63) * 128;
        } else {
          const int j = i - ni, rp = j / (E * 8), rr = (j >> 3) % E;
          a = reinterpret_cast<const char*>(p.ssp + (size_t)rp * 4096 + (size_t)(par * 8 + M.slot[rr]) * 256) + (j & 7) * 128;
        }
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(a));
      }
    }
#endif
    // (1 + w): the W2 epilogues' partial sums of squares and the combine read it from shared memory
""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
