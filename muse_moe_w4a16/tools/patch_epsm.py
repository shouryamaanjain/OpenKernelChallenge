"""EPSM: the external WGS kernel's epilogues read their constants through L1 (__ldg): the expert's global scale
(gsA / gsB[e]) and, in phase B, post_norm_w at the warp's two rows. The x producer's acquire polls (ld.acquire.gpu =
LDG.STRONG + CCTL.IVALL, a whole-L1 invalidate) run once per phase-B stage, so those loads miss and queue behind the
SM's in-flight weight bytes (local useg: phase-B whole-unit epilogue median ~1.1 us vs ~0.3 us in phase A).
With -DOKC_EPSM=1 (needs PRMTSC: the scale LUT in shared memory is unused):
  - lut[0..31] / lut[32..63] hold gsA / gsB of the local experts (loaded at kernel entry, before routing);
  - a phase-B whole-unit segment prefetches its warp's 16 post_norm_w rows (32 B, two cp.async by lanes 0-1) into
    lut[64 + 8 warp ..] when it starts; the epilogue waits for them (long landed) and tags the slot with the row block
    (lut[192 + warp] = r16); an epilogue whose tag matches reads smem, any other (a split unit's finisher) __ldg.
Hybrid file, _X_CUDA_SRC only; -DOKC_EPSM=1 (default 0: the code compiles as before).
usage: python tools/patch_epsm.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_EPSM\n#define OKC_EPSM 0  // tools/patch_epsm.py\n#endif\n"
    "#if OKC_EPSM && !OKC_PRMTSC\n#error \"EPSM keeps its constants in the (PRMTSC-unused) scale LUT\"\n#endif")
# epilogue: global scales from smem; phase B's post_norm_w rows from the warp's smem slot when tagged
rep("""    const float gsc = p.gsA[e] * TWO62;""", """    const float gsc = (OKC_EPSM ? __uint_as_float(S.lut[e]) : p.gsA[e]) * TWO62;""")
rep("""    const float gsc = p.gsB[e] * TWO62;
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;""",
    """    const float gsc = (OKC_EPSM ? __uint_as_float(S.lut[32 + e]) : p.gsB[e]) * TWO62;
#if OKC_EPSM
    const int wq = r16 & 15;  // this warp's slot (wg * 4 + wp)
    float nw0, nw1;
    if ((int)S.lut[192 + wq] == r16) {  // this warp's rows prefetched by its segment (EPSM)
      const __nv_bfloat16* nb = reinterpret_cast<const __nv_bfloat16*>(S.lut + 64 + wq * 8);
      nw0 = __bfloat162float(nb[g]);
      nw1 = __bfloat162float(nb[g + 8]);
    } else {
      nw0 = __bfloat162float(__ldg(p.normw + n0));
      nw1 = __bfloat162float(__ldg(p.normw + n0 + 8));
    }
    const float w0 = (1.f + nw0) * gsc, w1 = (1.f + nw1) * gsc;
#else
    const float w0 = (1.f + __bfloat162float(__ldg(p.normw + n0))) * gsc, w1 = (1.f + __bfloat162float(__ldg(p.normw + n0 + 8))) * gsc;
#endif""")
# segment start: a phase-B whole unit prefetches the warp's 16 post_norm_w rows
rep("""  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * (OKC_CSC ? 8192 : WGS_PIECE);""", """  const uint64_t xd0 = wg_desc(xring_s, 128, 4096);
  const unsigned char* pc0 = ring + wg * (OKC_CSC ? 8192 : WGS_PIECE);
#if OKC_EPSM
  if (PB && slot < 0) {  // EPSM: this warp's 16 post_norm_w rows of the unit, landed long before the epilogue
    if (lane == 0) S.lut[192 + wg * 4 + wp] = 0xFFFFFFFFu;  // (slot being refilled: no epilogue may read it until tagged)
    __syncwarp();
    if (lane < 2)
      cp_async16(S.lut + 64 + (wg * 4 + wp) * 8 + lane * 4, p.normw + ((u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp) * 16 + lane * 8, true);
  }
#endif""")
# whole-unit epilogue: wait for the prefetch, tag the slot
rep("""  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);""", """  const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;
#if OKC_EPSM
  if (PB) {
    if (lane < 2) asm volatile("cp.async.wait_all;\\n" ::: "memory");
    __syncwarp();
    if (lane == 0) S.lut[192 + (r16 & 15)] = (uint32_t)r16;  // (slot = wg * 4 + wp = r16 & 15: no extra live value)
    __syncwarp();
  }
#endif
#pragma unroll
  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);""")
# kernel entry: scales into the LUT, slot tags invalid
rep("""  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {""", """#if OKC_EPSM
  if (tid < 64) {  // EPSM: the local experts' global scales (gsA, gsB), loaded during routing
    const int e = tid & 31;
    S.lut[tid] = __float_as_uint(e < p.nloc ? (tid < 32 ? p.gsA[e] : p.gsB[e]) : 0.f);
  } else if (tid < 80) {
    S.lut[192 + tid - 64] = 0xFFFFFFFFu;  // no warp's post_norm_w slot is valid yet
  }
#endif
  for (int i = tid; i < (OKC_PRMTSC ? 0 : 256); i += NT) {""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
