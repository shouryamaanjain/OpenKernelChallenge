"""PBRT: one copy of the external WGS kernel's segment code for both phases (the phase becomes a run-time value).

wgs_seg<PB, NTT> was instantiated for both phases (16 variants, ~12-20 KB of SASS each) although its stage loop does
not depend on the phase: every CTA's first phase-B segments ran cold code fetched behind the in-flight weight stream
right at the A->B transition (H200 useg: first-NTT phase-B segments 1.13 vs 1.03 us per stage, wait1 p90 1.31 vs
0.29 us; the stage-completion timeline dips to ~0 for 2-4.5 us there). With -DOKC_PBRT=1 the phase is a run-time
argument of wgs_seg<NTT> / wgs_phase (called in a non-unrolled loop over the two phases), so a phase-B segment of a
token variant this CTA already ran in phase A starts on hot code; the phase-dependent parts (epilogue, flush, fixup
slot) branch at run time to the existing templated helpers. Hybrid file, _X_CUDA_SRC only; default 0: as before.
usage: python tools/patch_pbrt.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def cut(start_marker, end_marker):
    i = src.index(start_marker)
    j = src.index(end_marker, i)
    return i, j


rep_cnt = {}


def rep_in(s, old, new, cnt=1):
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    return s.replace(old, new)


src = rep_in(src, "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
             "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_PBRT\n#define OKC_PBRT 0  // tools/patch_pbrt.py\n#endif")

# the segment function: copy it, make the copy run-time-phase (wgs_seg_rt<NTT>(..., pb))
i0 = src.index("// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)\ntemplate <bool PB, int NTT>")
i1 = src.index("template <bool PB>\n__device__ __forceinline__ void wgs_phase(")
seg = src[i0:i1]
rt = seg
rt = rep_in(rt, "template <bool PB, int NTT>\n__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,\n                                        int& seq, WgsPend& pd) {",
            "template <int NTT>\n__device__ __forceinline__ void wgs_seg_rt(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,\n                                           int& seq, WgsPend& pd, const int pb) {")
rt = rep_in(rt, "  constexpr int UBL = PB ? 4 : 5;\n  const uint32_t k16c", "  const int UBL = pb ? 4 : 5;\n  const uint32_t k16c")
rt = rep_in(rt, "USEG(segi, 4, (unsigned long long)((PB ? 1 : 0) << 24", "USEG(segi, 4, (unsigned long long)((pb ? 1 : 0) << 24")
rt = rep_in(rt, "          wgs_flush<PB>(p, S, pd);", "          if (pb) wgs_flush<true>(p, S, pd); else wgs_flush<false>(p, S, pd);")
rt = rep_in(rt, "    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt)",
            "    float* fb = wgs_fix(p, pb) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt)")
rt = rep_in(rt, "pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};",
            "pd = WgsPend{(((OKC_WGSDFIN >> (pb ? 1 : 0)) & 1) && (pb ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};")
rt = rep_in(rt, "  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);",
            "  if (pb) {\n#pragma unroll\n    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<true>(p, S, j, r16, nt, d[nt]);\n  } else {\n#pragma unroll\n"
            "    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<false>(p, S, j, r16, nt, d[nt]);\n  }")
rt = rep_in(rt, "  if (!PB) xrel_enqueue(S, (u >> UBL) * 16 + ((u & ((1 << UBL) - 1)) >> 1));", "  if (!pb) xrel_enqueue(S, (u >> UBL) * 16 + ((u & ((1 << UBL) - 1)) >> 1));")
rt = rep_in(rt, "  if (!PB) pd = WgsPend{1, u, -1, 0};", "  if (!pb) pd = WgsPend{1, u, -1, 0};")
assert "PB" not in rt.replace("OKC_PBRT", "").replace("WGS_PB", ""), [l for l in rt.split("\n") if "PB" in l][:5]
rt = rt.replace("// one segment (stages [s0, s1) of unit u) on NTT n-tiles: accumulate, then finish (whole unit) or hand off (split)\n",
                "// PBRT: wgs_seg with the phase as a run-time value (one copy of the stage loop for both phases)\n", 1)

# the phase loop: a run-time-phase copy dispatching to wgs_seg_rt
j0 = src.index("template <bool PB>\n__device__ __forceinline__ void wgs_phase(")
j1 = src.index("// cost-weighted stage ranges: per-stage cost by the job's n-tiles", j0)
ph = src[j0:j1]
pr = ph
pr = rep_in(pr, "template <bool PB>\n__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {",
            "__device__ __forceinline__ void wgs_phase_rt(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq, const int pb) {")
pr = rep_in(pr, "  constexpr int UBL = PB ? 4 : 5;\n  WgsPend pd{0, 0, 0, 0};", "  const int UBL = pb ? 4 : 5;\n  WgsPend pd{0, 0, 0, 0};")
pr = rep_in(pr, "  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {", "  for (int gs = wgs_split(pb, g0, g1), ge = g1;;) {")
pr = rep_in(pr, "      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);",
            "      const int a0 = S.wgr[2 * pb], a1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, a0, a1);")
pr = rep_in(pr, "(s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));", "(s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, pb, u << 4, gridDim.x));")
for k in range(1, 8):
    pr = rep_in(pr, f"      case {k}: wgs_seg<PB, {k}>(p, S, ring, u, s0, s1, slot, seq, pd); break;",
                f"      case {k}: wgs_seg_rt<{k}>(p, S, ring, u, s0, s1, slot, seq, pd, pb); break;")
pr = rep_in(pr, "      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;",
            "      default: wgs_seg_rt<8>(p, S, ring, u, s0, s1, slot, seq, pd, pb); break;")
pr = rep_in(pr, "  wgs_flush<PB>(p, S, pd);\n#if OKC_XREL\n  if (!PB) xrel_done(S);\n#endif\n}",
            "  if (pb) wgs_flush<true>(p, S, pd); else wgs_flush<false>(p, S, pd);\n#if OKC_XREL\n  if (!pb) xrel_done(S);\n#endif\n}")
assert "PB" not in pr.replace("OKC_PBRT", ""), [l for l in pr.split("\n") if "PB" in l][:5]
pr = pr.replace("  // (__forceinline__: outlined by NVVM when it grows", "  // (PBRT run-time phase copy; __forceinline__: outlined by NVVM when it grows", 1)

# insert the run-time copies (only compiled with PBRT) after wgs_cta_of (a non-template wgs_phase_rt needs it declared)
ins = "#if OKC_PBRT\n" + rt + pr + "#endif\n"
k0 = src.index("__device__ __forceinline__ int wgs_cta_of(const Smem& S, int pb, int s, int G) {")
k1 = src.index("\n}\n", k0) + 3
src = src[:k1] + ins + src[k1:]

# the kernel: one non-unrolled loop over both phases
src = rep_in(src, """    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);""", """#if OKC_PBRT
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {  // PBRT: one copy of the segment code for both phases
      wgs_phase_rt(p, S, ring, S.wgr[2 * pb], S.wgr[2 * pb + 1], seq, pb);
      if (pb == 0) DBG(2); else DBG(3);
    }
#else
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
