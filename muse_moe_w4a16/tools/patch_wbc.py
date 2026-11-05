"""Patch the external WGS kernel with OKC_WBC=<b x 100> (off unless -DOKC_WBC=k, k > 0): phase-B stage ranges biased
against phase-A lateness. The skinny (<= 8 token) jobs sit at the end of the job list, so CTA c's phase-A range holds a
fraction a_c = clamp(c + 1 - u, 0, 1) of N8 stages (u = the first N8 cost position, in CTAs); on the H200 the N8-only
phase-A ranges end ~12% late and stay late through their (balanced) phase-B ranges (xlab20: phase-B end max - median
~9 us). Phase-B weights w_c = 1 - b (a_c - mean a): split points P(c) = totB W(c) / G, W(c) = c - b (max(0, c - u) -
c (G - u) / G) (W(0) = 0, W(G) = G, monotone for b < G / u). The fixup owner of the range's first (split) unit is
precomputed with the same P (wgs_cta_of keeps the equal split for phase A). Phase A is unchanged.
usage: python tools/patch_wbc.py in.py out.py"""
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


rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n", "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_WBC\n#define OKC_WBC 0\n#endif\n#ifndef OKC_WBCNEG\n#define OKC_WBCNEG 0\n#endif\n")
rep("  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n",
    "  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n"
    "  int wslotB;         // WBC: fixup owner of the first unit of this CTA's phase-B range (when it is split)\n")
rep("""__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
}
""", """#if OKC_WBC
// WBC: phase-B split point of CTA c (cost units); one formula for every caller, so the ranges tile [0, totB)
__device__ __forceinline__ uint32_t wbc_P(const Smem& S, int c, int G, float u) {
  const float cf = (float)c, Gf = (float)G;
  const float w = cf - ((OKC_WBCNEG ? -0.01f : 0.01f) * OKC_WBC) * (fmaxf(0.f, cf - u) - cf * (Gf - u) / Gf);
  const float x = (float)S.wtotB * w / Gf;
  return x <= 0.f ? 0u : (uint32_t)x;
}
#endif
__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {
  const int nj = S.njF + S.njS;
  wgs_prefix(S, nj);
  wgs_range(S, nj, 0, blockIdx.x, gridDim.x, S.wgr[0], S.wgr[1]);
#if OKC_WBC
  {
    const int G = gridDim.x, c = blockIdx.x;
    const float u = S.wtot ? (float)S.wcp[S.njF] * (float)G / (float)S.wtot : 0.f;  // N8 jobs start (in CTAs)
    const int g0 = wgs_stage_at(S, nj, 1, wbc_P(S, c, G, u));
    const int g1 = c == G - 1 ? (nj << 8) : wgs_stage_at(S, nj, 1, wbc_P(S, c + 1, G, u));
    S.wgr[2] = g0;
    S.wgr[3] = g1 > g0 ? g1 : g0;
    int own = c;
    if ((g0 & 15) != 0 && g1 > g0) {
      // the CTA holding the first stage of unit g0 >> 4: the largest c' with P(c') < the end of that stage
      const int s = (g0 >> 4) << 4, j = s >> 8;
      const uint32_t xe = (uint32_t)S.wcpB[j] + (uint32_t)((s & 255) + 1) * (uint32_t)wgs_cost(1, S.jC[j]);
      int lo = 0, hi = c;
      while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (wbc_P(S, mid, G, u) < xe) lo = mid; else hi = mid - 1;
      }
      own = lo;
    }
    S.wslotB = own;
  }
#else
  wgs_range(S, nj, 1, blockIdx.x, gridDim.x, S.wgr[2], S.wgr[3]);
#endif
}
""")
rep("    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));",
    "    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : (PB && OKC_WBC) ? *reinterpret_cast<volatile const int*>(&S.wslotB) : wgs_cta_of(S, PB, u << 4, gridDim.x));")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
