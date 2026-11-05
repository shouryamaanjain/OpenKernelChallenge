"""NODIV64: wgs_cta_of (the fixup owner of a split unit, run on split segments in the phase loop) estimated its CTA with a
64-bit unsigned divide, which compiles to a CALL into a divide subroutine placed far from the phase loop in the binary
(0x5a300 vs the call site at 0x30140 in the MAIN build): its first execution per CTA is a cold instruction fetch behind
the weight stream. A float estimate (off by at most one for tot < 2^32, G <= 160) feeds the exact 32-bit walk loops
that follow, so the result is unchanged. Hybrid file, _X_CUDA_SRC only; -DOKC_NODIV64=1 (default 0).
usage: python tools/patch_nodiv64.py in.py out.py"""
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


rep("#ifndef OKC_FIN2\n#define OKC_FIN2 0", "#ifndef OKC_NODIV64\n#define OKC_NODIV64 0  // tools/patch_nodiv64.py\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0")
rep("""  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);""",
    """#if OKC_NODIV64
  // float estimate (no 64-bit divide subroutine call: cold code behind the weight stream), fixed up exactly below
  int c = (int)((float)(xe - 1) * (float)G / (float)tot);
  if (c < 0) c = 0;
#else
  int c = (int)(((xe - 1) * (unsigned long long)G) / tot);
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
