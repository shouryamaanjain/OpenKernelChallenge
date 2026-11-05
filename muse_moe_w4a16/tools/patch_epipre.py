"""Patch a hybrid submission's external WGS kernel (_X_CUDA_SRC) with OKC_EPIPRE (off unless -DOKC_EPIPRE=1): a whole
unit's epilogue constants (phase A: the expert's global scale; phase B: global scale x (1 + post_norm_w) of the
thread's two rows) are loaded when its segment starts instead of at its end. Loads wait behind the SM's in-flight
weight TMA bytes (the response queue is FIFO: ~3 us at 108 KB on the H100), so the end-of-unit __ldg's put that wait
straight into every unit boundary (H200 useg: epi median 0.48 / p90 1.8 us per unit); 16 stages earlier they have
long arrived. Split units (finished by wgs_flush) are unchanged.
usage: python tools/patch_epipre.py in.py out.py [default]"""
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


rep("#ifndef OKC_FWARM\n", "#ifndef OKC_EPIPRE\n#define OKC_EPIPRE %d  // epilogue constants loaded at segment start (tools/patch_epipre.py)\n#endif\n#ifndef OKC_FWARM\n" % dflt)
# an epilogue variant that takes the preloaded constants
rep("""#if OKC_XREL
// XREL: this warp's phase-A completion of doneAs index idx""", """// EPIPRE: wgs_epi_tile with the constants loaded at the segment's start (c0: phase A gscale; phase B rows n0 / n0 + 8)
template <bool PB>
__device__ __forceinline__ void wgs_epi_tile_pre(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4,
                                                 float c0, float c1) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j];
  if (!PB) {
    const int col = r16 * 8 + g, ntt = (cnt + 7) >> 3;
    __nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = nt * 8 + 2 * t + h;
      if (tk < cnt) {
        const float gt = d4[h] * c0, up = d4[2 + h] * c0;
        const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
        st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
                     __float2bfloat16(probe_q(v)));
      }
    }
  } else {
    const int n0 = r16 * 16 + g, tok0 = nt * 8 + 2 * t;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int tk = tok0 + h;
      if (tk < cnt) {
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * c0);
        st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * c1);
      }
    }
  }
}
#if OKC_XREL
// XREL: this warp's phase-A completion of doneAs index idx""")
# the loads at the segment start
rep("""  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)""",
    """#if OKC_EPIPRE
  float epc0 = 0.f, epc1 = 0.f;  // this unit's epilogue constants (whole units), loaded now: see tools/patch_epipre.py
  if (slot < 0) {
    const int e = S.jE[u >> UBL];
    if (!PB) {
      epc0 = __ldg(p.gsA + e) * TWO62;
    } else {
      const int n0 = ((u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp) * 16 + g;
      const float gsc = __ldg(p.gsB + e) * TWO62;
      epc0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc;
      epc1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
    }
  }
#endif
  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)""")
rep("""  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);""",
    """#if OKC_EPIPRE
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile_pre<PB>(p, S, j, r16, nt, d[nt], epc0, epc1);
#else
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_EPIPRE =", dflt)
