"""Patch a hybrid submission's external WGS kernel with OKC_GS4MAX (0 = unchanged unless -DOKC_GS4MAX=k or the third
argument): jobs with at most k n-tiles (N <= 8 k tokens) commit their RS-wgmma (or MS1 mma.sync) work in groups of 4
k16 steps instead of OKC_WGSGS (2). Wide jobs keep 2-step groups: their accumulators need the registers (4-step
groups for every job spill or serialize the wgmma at 96 registers, C7512). Why: in the stage-loop replica
(bench/wgsrep.py) 4-step groups take an N16 stage from 1628 to 1564 cycles (half the commit / wait / fence
instructions per stage); locally GS4MAX 1-2 adds ~0.3% on top of MERGEF + NOFENCE (xlab62).
usage: python tools/patch_gs4.py in.py out.py [default]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_MS1\n#define OKC_MS1 1\n",
    "#ifndef OKC_GS4MAX\n#define OKC_GS4MAX %d  // WGS: 4-step commit groups for jobs of <= this many n-tiles (tools/patch_gs4.py)\n#endif\n"
    "#ifndef OKC_MS1\n#define OKC_MS1 1\n" % dflt)
rep("  constexpr int GS = OKC_WGSGS;\n  uint32_t af[2][GS][4];",
    "  constexpr int GS = (NTT <= OKC_GS4MAX) ? 4 : OKC_WGSGS;  // GS4MAX: 4-step commit groups for narrow jobs\n"
    "  uint32_t af[2][GS][4];")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_GS4MAX =", dflt)
