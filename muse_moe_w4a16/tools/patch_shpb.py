"""SHPB: the external WGS kernel's two phases share one copy of the consumer code. The phase becomes a run-time argument
(pbr) of wgs_phase / wgs_seg / wgs_flush / wgs_epi_tile, and with -DOKC_SHPB=1 only the PB = false instantiations
exist: one phase loop runs twice (pb = 0, 1), so phase B's stage loops are the same instructions phase A just ran
(H200 xlab53/71: the first phase-B segments of each n-tile count run their stages ~24% slower, 1.26 vs 1.02 us, and
the A->B gap p90 is ~2-2.6 us: cold phase-B code fetched behind the weight stream). Everything phase-dependent runs
once per segment (unit-index shift, fixup / count buffers, designated finisher, epilogue kind, doneAs release).
OKC_SHPB=0 (default): pbr is the template constant, the code compiles as before.
Hybrid file, _X_CUDA_SRC only. usage: python tools/patch_shpb.py in.py out.py"""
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


rep("#ifndef OKC_FIN2\n#define OKC_FIN2 0", "#ifndef OKC_SHPB\n#define OKC_SHPB 0  // tools/patch_shpb.py\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0")

# 1. epilogue tile
rep("""template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  if (!PB) {""", """template <bool PB>
__device__ __forceinline__ void wgs_epi_tile(const Params& p, const Smem& S, int j, int r16, int nt, const float* d4, int pbr) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int cnt = S.jC[j], jst = S.jS[j], e = S.jE[j];
  const bool pb = OKC_SHPB ? pbr != 0 : PB;
  if (!pb) {""")

# 2. flush
rep("""template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;""", """template <bool PB>
__device__ __forceinline__ void wgs_flush(const Params& p, Smem& S, WgsPend& pd, int pbr) {
  if (pd.kind == 0) return;
  const int tid = threadIdx.x, warp = WARP_IDX(tid), wg = warp >> 2, wp = warp & 3, wt = tid & 127;
  const int pbi = OKC_SHPB ? pbr : (PB ? 1 : 0);
  const int UBL = 5 - pbi;""")
rep("""  int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
  constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;  // designated finisher in this phase
  if constexpr (DF) {""", """  int* fc = wgs_cnt(p, pbi) + pd.slot * 4 + wg;
  const bool DF = (OKC_WGSDFIN >> pbi) & 1;  // designated finisher in this phase
  if (DF) {""")
rep("""  float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;""", """  float* fb = wgs_fix(p, pbi) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;
  const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;""")
rep("""        wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
      }
  }
  if (wt == 0) *fc = 0;
  if (!PB) {""", """        if (pbi) wgs_epi_tile<true>(p, S, j, r16, nt0 + k, d4, 1);
        else wgs_epi_tile<false>(p, S, j, r16, nt0 + k, d4, 0);
      }
  }
  if (wt == 0) *fc = 0;
  if (!pbi) {""")

# 3. segment
rep("""template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd) {""", """template <bool PB, int NTT>
__device__ __forceinline__ void wgs_seg(const Params& p, Smem& S, unsigned char* ring, int u, int s0, int s1, int slot,
                                        int& seq, WgsPend& pd, int pbr) {
  const int pbi = OKC_SHPB ? pbr : (PB ? 1 : 0);""")
rep("""  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  constexpr int UBL = PB ? 4 : 5;
  const uint32_t k16c""", """  const int wg = warp >> 2, wp = warp & 3, g = lane >> 2, wt = tid & 127;
  const int UBL = 5 - pbi;
  const uint32_t k16c""")
rep("USEG(segi, 4, (unsigned long long)((PB ? 1 : 0) << 24 | NTT << 16", "USEG(segi, 4, (unsigned long long)(pbi << 24 | NTT << 16")
rep("""          wgs_flush<PB>(p, S, pd);
          if (OKC_USEG && wt == 0) USEG(segi, 7, gtimer());""", """          wgs_flush<PB>(p, S, pd, pbi);
          if (OKC_USEG && wt == 0) USEG(segi, 7, gtimer());""")
rep("""    float* fb = wgs_fix(p, PB) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32""", """    float* fb = wgs_fix(p, pbi) + (size_t)(slot * 4 + wg) * WGS_FIXW + wt * 4;
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt)
      asm volatile("red.global.add.v4.f32""")
rep("pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};",
    "pd = WgsPend{(((OKC_WGSDFIN >> pbi) & 1) && (pbi ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};")
rep("""  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);""",
    """  // (the phase dispatch outside the tile loop: each loop is the compile-time epilogue of its phase)
  if (OKC_SHPB ? pbi != 0 : PB) {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<true>(p, S, j, r16, nt, d[nt], 1);
  } else {
#pragma unroll
    for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<false>(p, S, j, r16, nt, d[nt], 0);
  }""")
rep("""  if (!PB) xrel_enqueue(S, (u >> UBL) * 16 + ((u & ((1 << UBL) - 1)) >> 1));  // this warp's stores are issued""",
    """  if (!pbi) xrel_enqueue(S, (u >> UBL) * 16 + ((u & ((1 << UBL) - 1)) >> 1));  // this warp's stores are issued""")
rep("""  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred""",
    """  if (!pbi) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred""")

# 4. phase loop
rep("""template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {""",
    """template <bool PB>
__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq, int pbr) {
  const int pbi = OKC_SHPB ? pbr : (PB ? 1 : 0);""")
rep("""  constexpr int UBL = PB ? 4 : 5;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {""", """  const int UBL = 5 - pbi;
  WgsPend pd{0, 0, 0, 0};
#pragma unroll 1
  for (int gs = wgs_split(pbi, g0, g1), ge = g1;;) {""")
rep("""      const int a0 = S.wgr[2 * PB], a1 = S.wgr[2 * PB + 1], sp = wgs_split(PB, a0, a1);""",
    """      const int a0 = S.wgr[2 * pbi], a1 = S.wgr[2 * pbi + 1], sp = wgs_split(pbi, a0, a1);""")
rep("""    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, PB, u << 4, gridDim.x));""",
    """    const int slot = (s1 - s0 == 16) ? -1 : (s0 == 0 ? (int)blockIdx.x : wgs_cta_of(S, pbi, u << 4, gridDim.x));""")
for n in range(1, 8):
    rep(f"      case {n}: wgs_seg<PB, {n}>(p, S, ring, u, s0, s1, slot, seq, pd); break;",
        f"      case {n}: wgs_seg<PB, {n}>(p, S, ring, u, s0, s1, slot, seq, pd, pbi); break;")
rep("      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd); break;",
    "      default: wgs_seg<PB, 8>(p, S, ring, u, s0, s1, slot, seq, pd, pbi); break;")
rep("""  wgs_flush<PB>(p, S, pd);
#if OKC_XREL
  if (!PB) xrel_done(S);""", """  wgs_flush<PB>(p, S, pd, pbi);
#if OKC_XREL
  if (!pbi) xrel_done(S);""")

# 5. the call site: one phase loop for both phases
rep("""    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);
    DBG(3);""", """#if OKC_SHPB
#pragma unroll 1
    for (int pb = 0; pb < 2; ++pb) {
      wgs_phase<false>(p, S, ring, S.wgr[2 * pb], S.wgr[2 * pb + 1], seq, pb);
      if (pb == 0) DBG(2);
    }
#else
    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq, 0);
    DBG(2);
    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq, 1);
#endif
    DBG(3);""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
