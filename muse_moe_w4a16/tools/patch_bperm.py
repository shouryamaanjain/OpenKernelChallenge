"""BPERM: phase-B K-stages streamed in the order their phase-A inputs complete.

Phase-B stage st of job j reads inter columns 256 st .. +255, written by phase-A units 2 st and 2 st + 1 of the job
(the x producer waits for doneAs[j * 16 + st]); both producers stream a unit's stages 0..15 in order. With contiguous
stream-K phase-A ranges every CTA's last-processed phase-A unit completes at the very end of phase A, so about a
quarter of every job's phase-B stages cannot run before phase A is over everywhere, and phase B meets them in K order
(first-B wait1 p90 1-5 us, max 5-20 us; the H200 timeline's A->B dip). -DOKC_BPERM=1: right after the start-up join
(the consumers then wait several us for their first weights) each consumer warp takes one of its CTA's phase-B jobs:
lane a estimates when phase-A unit a of the job completes (its CTA(s), their cost-weighted REORD processing order:
fraction of the CTA's phase-A cost done at the unit's last stage), lanes s < 16 rank stage s by max(f(2 s), f(2 s + 1))
and the 16 ranks become a nibble permutation in shared memory. The producers map a phase-B stage position st to the
physical K slice pi_j(st) (weights address, doneAs index, inter slice); the consumers only see another K order
(different fp32 summation order, same math). Split units: both shares use the same pi_j. Jobs outside the CTA's
first 16 phase-B jobs (never in practice) keep the identity. Also turns on CTAOF32 (no 64-bit divide CALL).
Hybrid file, _X_CUDA_SRC only; default 0: compiles as before.
usage: python tools/patch_bperm.py in.py out.py   (in.py must have tools/patch_ctaof.py applied)"""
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


assert "OKC_CTAOF32" in src, "apply tools/patch_ctaof.py first"
rep("#ifndef OKC_CTAOF32\n#define OKC_CTAOF32 0  // tools/patch_ctaof.py\n#endif",
    "#ifndef OKC_BPERM\n#define OKC_BPERM 0  // tools/patch_bperm.py\n#endif\n"
    "#ifndef OKC_CTAOF32\n#define OKC_CTAOF32 OKC_BPERM  // tools/patch_ctaof.py\n#endif")
# shared memory: the permutations of this CTA's first 16 phase-B jobs + a ready flag
rep("""  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
#endif""", """  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
#if OKC_BPERM
  unsigned long long bperm[16];  // BPERM: phase-B stage order (nibble k = physical stage at position k), jobs wgr[2] >> 8 + i
  int bpready;                   // BPERM: bperm written (st.release.cta by consumer thread 0)
#endif
#endif""")
# helpers after wgs_cta_of
rep("""  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#endif""", """  while (c > 0 && tot * (uint32_t)c / (uint32_t)G >= xe) --c;
  return c;
}
#if OKC_BPERM
// phase-A cost position of stage x (0 .. nj * 512)
__device__ __forceinline__ uint32_t wgs_cpA(const Smem& S, int x) {
  const int j = x >> 9, r = x & 511;
  return (uint32_t)S.wcp[j] + (r ? (uint32_t)r * (uint32_t)WGS_COST(S, 0, S.jC[j]) : 0u);
}
// consumer warp w (all lanes): the stage order of this CTA's phase-B job (wgr[2] >> 8) + w, if it has one
__device__ __forceinline__ void wgs_bperm_job(Smem& S, int w, int ln) {
  const int b0 = S.wgr[2], b1 = S.wgr[3];
  if (b1 <= b0 || w > ((b1 - 1) >> 8) - (b0 >> 8)) return;  // (warp-uniform)
  const int j = (b0 >> 8) + w, nj = S.njF + S.njS, G = gridDim.x;
  const int x0 = (j * 32 + ln) * 16, x15 = x0 + 15;  // lane ln: phase-A unit ln of job j
  const int ce = wgs_cta_of(S, 0, x15, G);
  float f = 0.f;
#pragma unroll 1
  for (int c = wgs_cta_of(S, 0, x0, G); c <= ce; ++c) {
    int g0, g1;
    wgs_range(S, nj, 0, c, G, g0, g1);
    if (g1 <= g0) continue;
    const int sp = wgs_split(0, g0, g1), xl = min(x15, g1 - 1);
    const uint32_t cs = wgs_cpA(S, sp), ce1 = wgs_cpA(S, g1), cb = wgs_cpA(S, g0), cx = wgs_cpA(S, xl + 1);
    const uint32_t t = xl >= sp ? cx - cs : (ce1 - cs) + (cx - cb);  // REORD: [sp, g1) first, then [g0, sp)
    f = fmaxf(f, __fdividef((float)t, (float)(ce1 - cb)));
  }
  const float r = fmaxf(__shfl_sync(0xffffffffu, f, (2 * ln) & 31), __shfl_sync(0xffffffffu, f, (2 * ln + 1) & 31));
  int rank = 0;
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const float rk = __shfl_sync(0xffffffffu, r, k);
    rank += (rk < r || (rk == r && k < ln)) ? 1 : 0;
  }
  unsigned long long nib = ln < 16 ? ((unsigned long long)ln << (4 * rank)) : 0ull;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) nib |= __shfl_xor_sync(0xffffffffu, nib, o);
  if (ln == 0) S.bperm[w] = nib;
}
#endif
#endif""")
# producer-side helpers before the producers (after wgs_split)
rep("""  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}""", """  return (OKC_WGSREORD && pb == 0 && (g1 & 15) != 0 && ue > g0) ? ue : g0;
}
#if OKC_BPERM
// BPERM: physical phase-B K stage at position st of job j's unit (producers)
__device__ __forceinline__ int wgs_bst(const Smem& S, int j, int st) {
  const int k = j - (S.wgr[2] >> 8);
  return (unsigned)k < 16u ? (int)((S.bperm[k] >> (4 * st)) & 15ull) : st;
}
__device__ __forceinline__ void wgs_bperm_wait(const Smem& S) {
  int v = 0;
  do { asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(v) : "r"(smem_u32(&S.bpready)) : "memory"); } while (v == 0);
}
#define WGS_BST(S_, j_, st_, pb_) ((pb_) ? wgs_bst((S_), (j_), (st_)) : (st_))
#else
#define WGS_BST(S_, j_, st_, pb_) (st_)
#endif""")
# weight producer (both variants): physical phase-B stage
# (the 6-space line also matches inside the 8-space one: both producer variants)
rep("""      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + st)) * (size_t)WGS_GB;""",
    """      const unsigned char* src = base + ((size_t)(((S.jE[j] << ubl) + ub) * 16 + WGS_BST(S, j, st, pb))) * (size_t)WGS_GB;""", 2)
# producers wait for the permutations before their first phase-B stage
rep("""    for (; pb < 2; ++pb, i = 0, gs = -1) {
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
      if (gs < 0) gs = wgs_split(pb, g0, g1);""", """    for (; pb < 2; ++pb, i = 0, gs = -1) {
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
#if OKC_BPERM
      if (pb && gs < 0) wgs_bperm_wait(S);
#endif
      if (gs < 0) gs = wgs_split(pb, g0, g1);""")
rep("""  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;""", """  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
    const unsigned char* base = pb ? p.wBs : p.wAs;
#if OKC_BPERM
    if (pb) wgs_bperm_wait(S);
#endif""")
# x producer: dependency index and inter slice of the physical stage
rep("""  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;""", """  for (int pb = 0; pb < 2; ++pb) {
    const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1], sp = wgs_split(pb, g0, g1);
    const int ubl = pb ? 4 : 5;
    const __nv_bfloat16* xsrc = pb ? p.xB : p.xA;
#if OKC_BPERM
    if (pb) wgs_bperm_wait(S);
#endif""")
rep("""      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
#if OKC_XFAST""", """      const int u = gs >> 4, st = WGS_BST(S, (u >> ubl), gs & 15, pb);
      const int j = u >> ubl;
#if OKC_XFAST""")
# consumers: build the permutations right after the start-up join (they wait for their first weights anyway)
rep("""  wgs_gather(p, S);
  DBG(7);
  WS_JOIN();
  DBG(6);
  {""", """  wgs_gather(p, S);
  DBG(7);
#if OKC_BPERM
  if (tid == 0) S.bpready = 0;  // (ordered before the producers' polls by the join)
#endif
  WS_JOIN();
  DBG(6);
#if OKC_BPERM
  wgs_bperm_job(S, tid >> 5, tid & 31);
  CTA_SYNC();
  if (tid == 0) asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.bpready)), "r"(1) : "memory");
#endif
  {""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
