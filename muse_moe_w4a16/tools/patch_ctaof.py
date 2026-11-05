"""CTAOF: wgs_cta_of (the CTA holding stage s: a split unit's fixup slot) without the 64-bit divide.

Its first guess was ((xe - 1) * (u64)G) / tot: a 64-bit unsigned division, which ptxas emits as a CALL to a divide
subroutine placed at the very end of the ~370 KB W module (SASS 0x5a540, both moe_fused instances). Each CTA calls
it when its last phase-A segment and its first phase-B segment are split shares that do not start at stage 0, i.e.
right at the A->B transition, where an instruction fetch from a cold line queues behind the SM's in-flight weight
bytes (+3-5 us measured for cold code behind the TMA stream). -DOKC_CTAOF32=1: a float guess (__fdividef: inline
MUFU.RCP, no call), corrected exactly by the existing 32-bit integer loops (same result for every s).
Hybrid file, _X_CUDA_SRC only; default 0: compiles as before.
usage: python tools/patch_ctaof.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_CTAOF32\n#define OKC_CTAOF32 0  // tools/patch_ctaof.py\n#endif")
rep("""  // largest c with floor(tot * c / G) < xe
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
  if (c > G - 1) c = G - 1;""", """  // largest c with floor(tot * c / G) < xe
#if OKC_CTAOF32
  // CTAOF32: float first guess (no 64-bit divide subroutine CALL: cold code at the phase ends); the loops below
  // make it exact
  int c = (int)__fdividef((float)(xe - 1u) * (float)G, (float)tot);
  if (c < 0) c = 0;
#else
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
#endif
  if (c > G - 1) c = G - 1;""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
