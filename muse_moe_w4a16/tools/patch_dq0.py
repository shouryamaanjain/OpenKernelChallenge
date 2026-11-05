"""DQ0 (TIMING ONLY, wrong results: never submit): the external WGS kernel's stage loop skips the FP4 decode and the
scale multiplies (the A registers get cheap copies of the code word) but keeps every wgmma, wait, release and flush, so
the difference to the base bounds what a cheaper decode could gain on the H200 (consumer-bound at bs256 there).
-DOKC_DQ0=1: every WGS stage (both phases). Hybrid file, _X_CUDA_SRC only; default 0: compiles as before.
usage: python tools/patch_dq0.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_DQ0\n#define OKC_DQ0 0  // tools/patch_dq0.py (TIMING ONLY: no decode)\n#endif")
rep("""          uint32_t r0, r1, r2, r3;
          dq4(q, r0, r1, r2, r3);""", """          uint32_t r0, r1, r2, r3;
#if OKC_DQ0
          r0 = q; r1 = q ^ 1u; r2 = q ^ 2u; r3 = q ^ 3u;  // DQ0: timing-only bound (no decode, no scale multiplies)
          af[ci & 1][jj][0] = r0; af[ci & 1][jj][1] = r1; af[ci & 1][jj][2] = r2; af[ci & 1][jj][3] = r3;
          if (true) continue;
#endif
          dq4(q, r0, r1, r2, r3);""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
