"""Patch the external WGS kernel: the weight ring depth becomes a knob (OKC_WGSNS, default 3; the x ring is OKC_WGSNX)
and the barrier indices follow it (they were laid out for 3 weight slots). A 4-slot weight ring with a 2-slot x ring
fits the same shared memory (4 x 36 + 2 x 32 KB): one more 36-KB stage of weights in flight to absorb unit-end stalls.
usage: python tools/patch_xns.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("constexpr int WGS_NS = 3;                       // weight ring slots (36 KB; freed as soon as the codes are in registers)\n",
    "#ifndef OKC_WGSNS\n#define OKC_WGSNS 3\n#endif\n"
    "constexpr int WGS_NS = OKC_WGSNS;               // weight ring slots (36 KB; freed as soon as the codes are in registers)\n")
rep("constexpr int BW_F = 0, BW_E = 3, BX_F = 6, BX_E = 6 + WGS_NX;  // barrier indices\n",
    "constexpr int BW_F = 0, BW_E = WGS_NS, BX_F = 2 * WGS_NS, BX_E = 2 * WGS_NS + WGS_NX;  // barrier indices\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
