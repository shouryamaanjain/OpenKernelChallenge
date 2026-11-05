"""W2L2 (A path): phase-1 B rows (inter) come straight from L2: the loader's LTOUCH warms only phase-0 x rows (no
cp.async.ca touches of W2 rows, which complete in order behind the SM's in-flight bulk copies and make a consumer
load of the same lines merge into the pending miss), and load_b's first W2 try is ld.global.cg (an L2 hit under INAEL:
plain register loads bypass the TMA stream). HTOUCH (the helper's touch of each CTA's first phase-1 rows) is kept.
Default off = unchanged. usage: python tools/patch_w2l2.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
END = src.index('_D1K_CUDA = r"""')


def rep(a, b, n=1):
    global src
    head, tail = src[:END], src[END:]
    assert head.count(a) == n, (a[:80], head.count(a))
    src = head.replace(a, b) + tail


# LTOUCH (both loader copies): x rows only under W2L2
rep("""#else
        if (d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
          for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {""", """#elif defined(W2L2)
        if (d.ncols <= LT_MAXR && d.kind == 1) {  // W2L2: phase-0 x rows only
#else
        if (d.ncols <= LT_MAXR && (d.kind == 1 || *reinterpret_cast<volatile int*>(&S.ready1[d.e]))) {
#endif
          for (int i = lane; i < d.ncols * (HD * 2 / 32); i += 32) {""", n=2)
# load_b: the first W2 try through L2
rep("""#ifdef MOE_FR
        if (false) {
#else
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
#endif""", """#ifdef MOE_FR
        if (false) {
#elif defined(W2L2)
        if (false) {  // W2L2: every try through L2
#else
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
#endif""")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
