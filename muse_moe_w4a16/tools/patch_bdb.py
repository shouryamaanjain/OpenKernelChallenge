"""Patch an A-path submission (sub_v180f-style, A-only builds) with BDB: B fragments of the NEXT W2 run prefetched into
a second register set while the current unit computes. The producer writes the next run's key into each A-unit
descriptor (Desc.boff, unused by A units; 0 = no hint): the next static item's key when that item is a W2 unit, and,
for phase 0's last static item and its pool units, the key of the CTA's first phase-1 item (the W13 -> W2 handoff:
that expert's W13 rows are complete by mid phase 0 under the two-group split). The consumer, reading the descriptor
it reads anyway (no barrier probe), issues the W2 rows of a hinted run into bq2 (L2 loads, not waited for) and at the
run's first unit copies bq2 into bq after a sentinel check (stale rows: the usual load_b). Only W2 runs are prefetched
(x rows mostly hit L1). The a8 consumer uses ~121 registers of its 224: bq2's 64 fit. Without -DBDB unchanged.
usage: python tools/patch_bdb.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:200])
    src = src.replace(old, new)


# --- producer: next-run hints in the default item loop -----------------------------------------------------------
rep("""  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    const int k0 = ph == 0 ? S.first : 0;
    n += k0;
    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }""", """#ifdef BDB
  // the key of a W2 item for the consumers' B prefetch (0: no hint)
  auto bdb_key = [](const Desc& x) -> int {
    return x.kind == 2 ? (int)((2u << 28) | ((unsigned)x.e << 22) | ((unsigned)x.col0 << 6) | (unsigned)x.ncols) : 0;
  };
  int bdb_h1 = 0;  // the CTA's first phase-1 item (the handoff's W2 run)
  {
    const int ni1 = n_items(S, 1);
    if (ni1 > 0) {
      Desc d1;
      get_item(S, 1, 0, d1);
      bdb_h1 = bdb_key(d1);
    }
  }
#endif
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    const int k0 = ph == 0 ? S.first : 0;
    n += k0;
    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
#ifdef BDB
      if (k + 1 < ni) {
        Desc dn;
        get_item(S, ph, k + 1, dn);
        d.boff = bdb_key(dn);
      } else {
        d.boff = ph == 0 ? bdb_h1 : 0;
      }
#endif
      emit(d, ph);
    }""")
rep("""#else
    while (D > 0) {
      const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
      if (u >= D) break;
      for (int q = u; q < min(u + DQ_GRAB, D); q++) {
        Desc d;
        a_item(S, ph, j0 + q, d);
        emit(d, ph);
      }
    }
#endif
  }""", """#else
    while (D > 0) {
      const int u = atomicAdd(p.ctrl + S.cbase + C_DQ + ph, DQ_GRAB);
      if (u >= D) break;
      for (int q = u; q < min(u + DQ_GRAB, D); q++) {
        Desc d;
        a_item(S, ph, j0 + q, d);
#ifdef BDB
        d.boff = ph == 0 ? bdb_h1 : 0;
#endif
        emit(d, ph);
      }
    }
#endif
  }""")
rep("""__device__ __forceinline__ void load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
                                       uint4 (&bq)[8][2]) {""", """__device__ __forceinline__ void load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
                                       uint4 (&bq)[8][2], bool pre = false) {""")
rep("""    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < JPW; j++) {
#ifdef MOE_FR
        if (false) {
#else
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
#endif""", """    for (;;) {
      bool stale = false;
#pragma unroll
      for (int j = 0; j < JPW; j++) {
#ifdef BDB
        if (pre) {  // BDB: the rows are in bq already (prefetched one unit or more ahead): check them only
        } else
#endif
#ifdef MOE_FR
        if (false) {
#else
        if (ns == 64) {  // first try through L1 (prefetched); retries bypass it
#endif""")
rep("""      if (!__any_sync(FULL, stale)) break;
#ifdef DBG_B
      if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4 + 1]++;
#endif""", """      if (!__any_sync(FULL, stale)) break;
#ifdef BDB
      pre = false;  // stale prefetch: reload like a normal first try
#endif
#ifdef DBG_B
      if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4 + 1]++;
#endif""")
# --- consumer: second B register set, swap at the run's first unit, prefetch on a hint -------------------------------
rep("""      uint4 bq[8][2];
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif""", """      uint4 bq[8][2];
#ifdef BDB
      uint4 bq2[8][2];
      int key2 = -1;  // the run whose W2 rows bq2 holds (in flight or landed)
#endif
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif""")
rep("""          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#ifdef A16S""", """#ifdef BDB
          {
            // one load_b call site (a second inlined copy of it and its sentinel scans cost ~1000 SASS instructions):
            // a prefetched run hands bq2 over and load_b only verifies it (its sentinel loop, reloading if stale)
            bool pre = false;
            if (d.kind == 2 && key == key2) {
#pragma unroll
              for (int j = 0; j < 8; j++) {
                bq[j][0] = bq2[j][0];
                bq[j][1] = bq2[j][1];
              }
              key2 = -1;
              pre = true;
            }
            if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq, pre);
          }
#else
          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#endif
#ifdef A16S""")
rep("""#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};""", """#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#endif
#ifdef BDB
        if (d.boff != 0) {  // a hinted W2 run ahead: its rows into bq2 now, not waited for
          const unsigned nk = (unsigned)d.boff;
          const int ne = (int)((nk >> 22) & 63u), ncol0 = (int)((nk >> 6) & 0xFFFFu), nnc = (int)(nk & 63u);
          const int nkey = (2 << 24) | (ne << 16) | ncol0;
          if (nkey != key_prev && nkey != key2) {
            const int g = lane >> 2, c = lane & 3;
            const bool valid = g < nnc;
            const int pair = valid ? (int)S.pairs[S.off[ne] + ncol0 + g] : 0;
            const __nv_bfloat16* src = p.inter + S.coff + (size_t)pair * HD + warp * KPW + 16 * c;
#pragma unroll
            for (int j = 0; j < JPW; j++) {
              bq2[j][0] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64)) : make_uint4(0, 0, 0, 0);
              bq2[j][1] = valid ? __ldcg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
            }
            key2 = nkey;
          }
        }
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};""")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
