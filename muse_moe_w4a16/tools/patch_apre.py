"""APRE: the A path's consumer warps load the B fragments of their CTA's first A unit straight from the routing ids
and x at kernel entry (bs <= 8 builds with FASTD1 + IDXORD: the first unit is FASTD1's early unit a0 of expert e0,
its token columns are e0's tokens in id order, which build_order's pair lists reproduce), so the first unit's B rows
no longer wait for the routing pass and the descriptor and no longer queue behind the early weight stages. The run's
token-reuse check then skips load_b for that unit (a mismatch would just reload: correctness never depends on it).
Our CUDA_SRC only (the hybrid's external section is untouched); -DAPRE (default off).
usage: python tools/patch_apre.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


# 1. the prefetch at the start of consumer()
rep("""__device__ void consumer(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring, uint32_t ring_s,
                         float4* part, uint32_t bars_s, int warp, int lane) {
  int n = 0, na = 0, nw13 = 0;""", """__device__ void consumer(const Params& p, Sched& S, const Desc* descs, const unsigned char* ring, uint32_t ring_s,
                         float4* part, uint32_t bars_s, int warp, int lane) {
  int n = 0, na = 0, nw13 = 0;
#if defined(APRE) && defined(FASTD1) && defined(IDXORD) && defined(DBG_NOW) && !defined(MPASS) && !defined(WGATE)
  // APRE: this warp's B fragments of the CTA's first A unit (FASTD1's early unit a0: expert e0, token columns = e0's
  // tokens in id order, as build_order lists them), from the routing ids and x at entry
  uint4 bq_pre[8][2];
  int tok_pre = -2;
  bool pre_ok = false;
  if (p.M <= 8 && !p.rr) {
    const int npairs = p.M * TOPK;
    const int le = (lane < npairs ? __ldg(p.ids + lane) : -1) - p.local_start;
    const int le2 = (32 + lane < npairs ? __ldg(p.ids + 32 + lane) : -1) - p.local_start;
    const bool v1 = lane < npairs && (unsigned)le < (unsigned)NEXP, v2 = 32 + lane < npairs && (unsigned)le2 < (unsigned)NEXP;
    const unsigned lm = __reduce_or_sync(FULL, (v1 ? 1u << le : 0u) | (v2 ? 1u << le2 : 0u));
    const int n_a = __popc(lm);
    if (n_a > 0) {
      const int G = gridDim.x, b = blockIdx.x;
      const int nAll = n_a * NMT1, D = min(nAll / 4, DQ_PER_CTA * G), nA = nAll - D;
      const int P = (n_a + 1) / 2 * NMT1;
#ifdef NOGRP2
      const bool two = false;
#else
      const bool two = n_a >= 2 && P < nA;
#endif
      const int cP = acost(P, 0), cA = acost(nA, 0);
      const int a0 = two ? aunit(b * cP / G, 0) : aunit(b * cA / G, 0);
      const int a1 = two ? aunit((b + 1) * cP / G, 0) : aunit((b + 1) * cA / G, 0);
      if (a1 > a0) {
        const int e0 = (int)__fns(lm, 0, a0 / NMT1 + 1);
        const unsigned long long mm = (unsigned long long)__ballot_sync(FULL, v1 && le == e0) |
                                      ((unsigned long long)__ballot_sync(FULL, v2 && le2 == e0) << 32);
        const int g = lane >> 2, c = lane & 3;
        int tg = -1;
        if (g < __popcll(mm)) {
          unsigned long long x = mm;
          for (int k = 0; k < g; k++) x &= x - 1;
          tg = (__ffsll((long long)x) - 1) >> 3;
        }
        tok_pre = tg;
        const __nv_bfloat16* src = p.x + (size_t)(tg >= 0 ? tg : 0) * HD + warp * KPW + 16 * c;
#pragma unroll
        for (int j = 0; j < JPW; j++) {
          bq_pre[j][0] = tg >= 0 ? __ldg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
          bq_pre[j][1] = tg >= 0 ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
        }
        pre_ok = true;
      }
    }
  }
#endif""")
# 2. the first A run starts from the prefetched fragments
rep("""      uint4 bq[8][2];
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif""", """      uint4 bq[8][2];
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif
#if defined(APRE) && defined(FASTD1) && defined(IDXORD) && defined(DBG_NOW) && !defined(MPASS) && !defined(WGATE)
      if (pre_ok) {  // APRE: the first run's token columns were loaded at entry (reused if they match)
#pragma unroll
        for (int j = 0; j < JPW; j++) { bq[j][0] = bq_pre[j][0]; bq[j][1] = bq_pre[j][1]; }
        key_prev = 1 << 24;
        tok_prev = tok_pre;
        pre_ok = false;
      }
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
