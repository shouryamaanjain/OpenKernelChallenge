"""CPFW (A path): right after the routing set-up picks this call's control set (S.cbase), CTAs 0..3 prefetch its 4
lines (128 ints: the pool claim counters C_DQ and the per-expert completion counts C_CNT1 / C_CNT2) into L2 with
evict_last. The previous call zeroed the set and the judge's flush pushed it to DRAM, so the first pool claim (every
CTA at about the same time, mid-stream, an atomic with return that waits behind the SM's TMA bytes) and the first
count updates would each wait for a DRAM fill of the line. Default off = unchanged.
usage: python tools/patch_cpfw.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
END = src.index('_D1K_CUDA = r"""')


def rep(a, b, n=1):
    global src
    head, tail = src[:END], src[END:]
    assert head.count(a) == n, (a[:80], head.count(a))
    src = head.replace(a, b) + tail


rep("""  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;""",
    """  __syncthreads();
#ifdef CPFW
  if (blockIdx.x < (CSET + 31) / 32 && tid == 0)
    asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p.ctrl + S.cbase + 32 * blockIdx.x));
#endif
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
