"""Patch a PBAW-patched hybrid (tools/patch_pbaw.py output) so PBAW (phase-A whole-unit pool) and PBP (phase-B chunk
pool) can run together: one queue per launch with one running index per reader across both phases (the weight
producer posts phase A's pooled units, -1, then phase B's chunks, -1; the x producer and the consumers read in order).
usage: python tools/patch_pbq.py in_pbaw.py out.py"""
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


assert "OKC_PBAW" in src, "apply tools/patch_pbaw.py first"
rep('  static_assert(!OKC_PBP, "PBAW: one queue per launch (PBP off)");\n', "")
# ---- weight producer: one running post index (qm) for both pools
rep("  int ws = 0, n = 0;\n  uint32_t wph = 0;\n  int pb = 0, i = 0, gs = -1;",
    "  int ws = 0, n = 0;\n  uint32_t wph = 0;\n  int pb = 0, i = 0, gs = -1;\n  int qm = 0;  // PBAW / PBP: queue entries posted")
rep("""        for (int m = 0;; ++m) {
          if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 6000 + m);
          int k = nch > 0 ? atomicAdd(p.ctr + 0, 1) : nch;
          if (k >= nch) k = -1;
          S.pq[m & 15] = k;
          asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(m + 1) : "memory");
          if (k < 0) break;""", """        for (;; ++qm) {
          if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 6000 + qm);
          int k = nch > 0 ? atomicAdd(p.ctr + 0, 1) : nch;
          if (k >= nch) k = -1;
          S.pq[qm & 15] = k;
          asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(qm + 1) : "memory");
          if (k < 0) { ++qm; break; }""")
rep("""    for (int m = 0;; ++m) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 7000 + m);
      int k = nch > 0 ? atomicAdd(p.ctr + 1, 1) : nch;
      if (k >= nch) k = -1;
      S.pq[m & 15] = k;
      asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(m + 1) : "memory");""",
    """    for (;; ++qm) {
      if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 7000 + qm);
      int k = nch > 0 ? atomicAdd(p.ctr + 1, 1) : nch;
      if (k >= nch) k = -1;
      S.pq[qm & 15] = k;
      asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.pqn)), "r"(qm + 1) : "memory");""")
# ---- x producer: one running read index
rep("  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;",
    "  unsigned char* xring = ring + WGS_NS * UNIT_BYTES;\n  int xs = 0, n = 0;\n  int qm = 0;  // PBAW / PBP: queue entries read")
rep("""      for (int m = 0;; ++m) {
        for (;;) {
          int q;
          asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
          if (q > m) break;
          __nanosleep(32);
        }
        const int k = S.pq[m & 15];
        if (k < 0) break;
        const int u = us + k, j = u >> 5;""", """      for (;; ++qm) {
        for (;;) {
          int q;
          asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
          if (q > qm) break;
          __nanosleep(32);
        }
        const int k = S.pq[qm & 15];
        if (k < 0) { ++qm; break; }
        const int u = us + k, j = u >> 5;""")
rep("""    for (int m = 0;; ++m) {
      for (;;) {
        int q;
        asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
        if (q > m) break;
        __nanosleep(32);
      }
      const int k = S.pq[m & 15];""", """    for (;; ++qm) {
      for (;;) {
        int q;
        asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(q) : "r"(smem_u32(&S.pqn)) : "memory");
        if (q > qm) break;
        __nanosleep(32);
      }
      const int k = S.pq[qm & 15];""")
# ---- consumers: one running read index across both phases
rep("__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq) {",
    "__device__ __forceinline__ void wgs_phase(const Params& p, Smem& S, unsigned char* ring, int g0, int g1, int& seq, int& pm) {")
rep("  for (int gs = wgs_split(PB, g0, g1), ge = g1, pm = 0;;) {", "  for (int gs = wgs_split(PB, g0, g1), ge = g1;;) {")
rep("    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq);", "    int pm = 0;  // PBAW / PBP: queue entries consumed\n    wgs_phase<false>(p, S, ring, S.wgr[0], S.wgr[1], seq, pm);")
rep("    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq);", "    wgs_phase<true>(p, S, ring, S.wgr[2], S.wgr[3], seq, pm);")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
