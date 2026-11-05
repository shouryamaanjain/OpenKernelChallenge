"""OKC_OOOB (external WGS kernel, default 0 = unchanged): phase-B stages run in READINESS order inside each segment.
A phase-B stage st of job j needs inter columns 256 st..+255 (doneAs[j * 16 + st] == 8): when a segment's first
K-slices come from a late phase-A CTA, the consumers used to wait at the segment start (local wait1 max 10-25 us)
although later K-slices were ready. The K sum is order-free, so the weight producer issues a segment's stages ready
ones first (a readiness snapshot of the NEXT segment is loaded, relaxed, when a segment starts: no stall), then the
rest in order; it publishes each slot's stage (slotst / slotseq, release.cta) and the x producer follows (acquire.cta,
then its own doneAs acquire as before). The consumers only count stages: unchanged.
usage: python tools/patch_ooob.py in.py out.py"""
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


rep("#define OKC_WGSFINSS 1", "#ifndef OKC_OOOB\n#define OKC_OOOB 0  // tools/patch_ooob.py: phase-B stages in readiness order\n#endif\n#define OKC_WGSFINSS 1")
rep("  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n#endif",
    "  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges\n"
    "  int slotst[8];      // OOOB: the stage the weight producer put in each ring slot (phase B)\n"
    "  int slotseq[8];     // OOOB: its stage counter n (release.cta after slotst)\n#endif")
# weight producer: phase-B issue order
rep("""  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;""", """  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;
#if OKC_OOOB
  int oo_rem = 0, oo_s0 = 0, oo_nu = -1, oo_ns0 = -1, oo_nlen = 0;
  unsigned oo_rdy = 0u, oo_rest = 0u;
  int oo_v[16];  // the next segment's doneAs snapshot (loads in flight while this segment streams)
#endif""")
rep("""        if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);""",
    """        if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
        const int u = gs >> 4;
#if OKC_OOOB
        int st = gs & 15;
        if (pb) {
          if (oo_rem == 0) {  // a phase-B segment starts at gs: [s0, s0 + len) of unit u (phase B never wraps)
            oo_s0 = gs & 15;
            const int len = min(16 - oo_s0, g1 - gs);
            unsigned m = 0u;
            if (oo_nu == u && oo_ns0 == oo_s0) {
#pragma unroll
              for (int k = 0; k < 16; ++k) m |= (k < oo_nlen && oo_v[k] >= 8 ? 1u : 0u) << k;
            }
            const unsigned all = len >= 32 ? 0xffffffffu : ((1u << len) - 1u);
            oo_rdy = m & all;
            oo_rest = all & ~oo_rdy;
            oo_rem = len;
            // snapshot of the next segment's K-slices (relaxed: only an order hint; the x producer still acquires)
            const int gn = gs + len;
            oo_nu = -1;
            if (gn < g1) {
              const int un = gn >> 4, jn = un >> ubl, s0n = gn & 15;
              oo_nu = un; oo_ns0 = s0n; oo_nlen = min(16 - s0n, g1 - gn);
#pragma unroll
              for (int k = 0; k < 16; ++k) {
                int v = 8;
                if (k < oo_nlen) asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];\\n" : "=r"(v) : "l"(p.doneAs + jn * 16 + s0n + k) : "memory");
                oo_v[k] = v;
              }
            }
          }
          int k;
          if (oo_rdy) { k = __ffs(oo_rdy) - 1; oo_rdy &= oo_rdy - 1u; }
          else { k = __ffs(oo_rest) - 1; oo_rest &= oo_rest - 1u; }
          st = oo_s0 + k;
          --oo_rem;
        }
#else
        const int st = gs & 15;
#endif
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
#if OKC_OOOB
        if (pb) {
          S.slotst[ws] = st;
          asm volatile("st.release.cta.shared.u32 [%0], %1;\\n" ::"r"(smem_u32(&S.slotseq[ws])), "r"(n) : "memory");
        }
#endif""")
# x producer: follow the weight producer's phase-B order
rep("""      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
      const int u = gs >> 4, st = gs & 15;
      const int j = u >> ubl;
#if OKC_XFAST""", """      if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
#if OKC_OOOB
      const int u = gs >> 4;
      int st = gs & 15;
#else
      const int u = gs >> 4, st = gs & 15;
#endif
      const int j = u >> ubl;
#if OKC_XFAST""")
rep("""      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
      if (j != curj) {""", """      if (n >= WGS_NX) wgs_wait(S.bars + BX_E + xs, xph ^ 1, 2000000 + gs);
#if OKC_OOOB
      if (pb) {  // the weight producer's choice for this slot (it publishes before its TMA)
        uint32_t sq;
        do {
          asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\\n" : "=r"(sq) : "r"(smem_u32(&S.slotseq[xs])) : "memory");
        } while ((int)sq != n);
        st = S.slotst[xs];
      }
#endif
      if (j != curj) {""")
# slotseq starts invalid
rep("""    S.seq = 0;
    S.fseq = 0;""", """    S.seq = 0;
    S.fseq = 0;
#if OKC_WGS
    for (int w = 0; w < 8; ++w) S.slotseq[w] = -1;
#endif""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
