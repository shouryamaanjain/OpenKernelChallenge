"""Patch a hybrid submission's external WGS kernel with OKC_MERGEF (off unless -DOKC_MERGEF=1 or the third argument):
one full barrier per ring slot for the weights AND the x slice of a stage. The weight producer and the x producer
both arrive on the weights' full barrier BW_F + slot (count 2, each with its own expect_tx), and the consumer warps
wait once per stage instead of twice. Needs WGS_NX == WGS_NS (both rings advance one slot per stage, in the same
stage order). Why: the W stage-loop replica (bench/wgsrep.py, PIPE=1) spends ~175 cycles per 36 KB stage on the ring
protocol; the merged wait saves ~25-31 of them (N16 1803 -> 1772, N32 2037 -> 2012 cycles; DRAM-streamed 1896 -> 1882).
usage: python tools/patch_mergef.py in.py out.py [default]"""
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
    "#ifndef OKC_MERGEF\n#define OKC_MERGEF %d  // WGS: one full barrier per slot for weights + x (tools/patch_mergef.py)\n#endif\n"
    "#ifndef OKC_MS1\n#define OKC_MS1 1\n" % dflt)
rep('static_assert(BX_E + WGS_NX <= 24, "WGS barriers");',
    'static_assert(BX_E + WGS_NX <= 24, "WGS barriers");\n'
    'static_assert(!OKC_MERGEF || WGS_NX == WGS_NS, "MERGEF: the x and weight rings must have the same slots");')
rep("    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);",
    "    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? (OKC_MERGEF ? 2 : 1) : k < BX_F ? NW : k < BX_E ? 1 : NW);")
rep("      uint64_t* bar = S.bars + BX_F + xs;",
    "      uint64_t* bar = S.bars + (OKC_MERGEF ? BW_F : BX_F) + xs;  // (MERGEF: the stage's one full barrier)")
rep("    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);",
    "    if (!OKC_MERGEF) wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_MERGEF =", dflt)
