"""NWPF (WGS W path, phase B): the unit epilogue loads the post-norm weights normw[n0], normw[n0 + 8] for its rows
at epilogue time (two __ldg per 16-row tile: an L1 miss per unit, an L2 round trip queued behind the SM's in-flight
weight bytes, ~0.3-0.5 us of the phase-B 'epi' median on the H200). With -DOKC_NWPF=1 a phase-B segment loads its
rows' (1 + w) into two registers at its start (latency hidden by the segment's stages) and hands them to its
whole-unit epilogue; split-unit finishes (wgs_flush) keep the old loads. Default 0 = unchanged.
usage: python tools/patch_nwpf.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()


ALT = src.index('_X_ALT_SRCS["helper0"]')  # alternative embedded sources: patch the main source only


def rep(a, b):
    global src
    k = src.find(a)
    assert 0 <= k < ALT, (a[:80], k)
    src = src[:k] + b + src[k + len(a):]


rep("#ifndef OKC_EPITANH\n", "#ifndef OKC_NWPF\n#define OKC_NWPF 0  // tools/patch_nwpf.py: phase-B segments load their epilogue rows' (1 + w) at segment start\n#endif\n#ifndef OKC_EPITANH\n")
rep("__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {",
    "__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4,\n"
    "                                             float pnw0 = 0.f, float pnw1 = 0.f, bool hpnw = false) {")
rep("    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;",
    "    const float w0 = (hpnw ? pnw0 : 1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc,\n"
    "                w1 = (hpnw ? pnw1 : 1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;")
# segment start: after the slot-0 descriptor setup in wgs_seg
rep("  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);\n",
    "  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);\n"
    "#if OKC_NWPF\n"
    "  float pnw0 = 0.f, pnw1 = 0.f;\n"
    "  if constexpr (PB) {  // NWPF: this segment's epilogue rows (whole units), loaded now, used after its stages\n"
    "    const int n0p = ((u & 15) * 16 + wg * 4 + wp) * 16 + g;\n"
    "    pnw0 = 1.f + __bfloat162float(__ldg(p.normw + n0p));\n"
    "    pnw1 = 1.f + __bfloat162float(__ldg(p.normw + n0p + 8));\n"
    "  }\n"
    "#endif\n")
rep("  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);",
    "#if OKC_NWPF\n"
    "  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt], pnw0, pnw1, PB);\n"
    "#else\n"
    "  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\n"
    "#endif")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
