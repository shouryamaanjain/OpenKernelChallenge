"""Patch an A-path submission (sub_v180f-style, A-only builds) with BPIPE: the B fragments of the next W2 run are loaded
INTO bq while the current unit computes -- after each granule's MMAs the two 64-K B groups it used are free, so the
next run's rows for them are issued right then (no extra registers, no shared memory, ~3/4 of a unit of lead).
Which unit is next comes from the producer: the next static item's key in the current descriptor (Desc.boff, unused
by A units; W2 runs only), and for the W13 -> W2 handoff the index of the CTA's last phase-0 unit (S.p0last, written
when its pool claim fails) with its first phase-1 item's key (S.bdbh1). The switch unit skips load_b, runs its MMAs,
then lets load_b check the rows' sentinels (pre = true); if any row was still unwritten, load_b reloads and the unit's
MMAs run again (same call site), before the slot is released. A unit that consumed a prefetch does not prefetch.
Without -DBPIPE the build is unchanged.
usage: python tools/patch_bpipe.py in.py out.py"""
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


def rep_in_fn(sig, old, new):
    # replace the first occurrence of old after the function signature sig (which must be unique)
    global src
    assert src.count(sig) == 1, sig
    i0 = src.index(sig)
    i1 = src.index(old, i0)
    src = src[:i1] + new + src[i1 + len(old):]


# --- Sched fields ----------------------------------------------------------------------------------------------------
rep("""  int p0end;                 // HTLATE: the producer is past phase 0's static range (the handoff is a few units away)
""", """  int p0end;                 // HTLATE: the producer is past phase 0's static range (the handoff is a few units away)
#ifdef BPIPE
  int p0last, bdbh1;         // BPIPE: the CTA's last phase-0 unit (slot sequence no.) / its first phase-1 item's key
#endif
""")
rep("""S.pdone = 0; S.gate = 0; S.gatecnt = 0;""", """S.pdone = 0; S.gate = 0; S.gatecnt = 0;
#ifdef BPIPE
    S.p0last = -1; S.bdbh1 = 0;
#endif
""")
# --- producer: hints --------------------------------------------------------------------------------------------------
rep("""  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    const int k0 = ph == 0 ? S.first : 0;
    n += k0;
    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }""", """#ifdef BPIPE
  // the key of a W2 item for the consumers' pipelined B load (0: no hint)
  auto bp_key = [](const Desc& x) -> int {
    return x.kind == 2 ? (int)((2u << 28) | ((unsigned)x.e << 22) | ((unsigned)x.col0 << 6) | (unsigned)x.ncols) : 0;
  };
  if (n_items(S, 1) > 0) {
    Desc d1;
    get_item(S, 1, 0, d1);
    *reinterpret_cast<volatile int*>(&S.bdbh1) = bp_key(d1);
  }
#endif
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    const int k0 = ph == 0 ? S.first : 0;
    n += k0;
#ifdef BPIPE
    Desc dn;
    if (k0 < ni) get_item(S, ph, k0, dn);
    for (int k = k0; k < ni; k++) {
      Desc d = dn;
      if (k + 1 < ni) {
        get_item(S, ph, k + 1, dn);
        d.boff = bp_key(dn) != bp_key(d) ? bp_key(dn) : 0;
      }
      emit(d, ph);
    }
#else
    for (int k = k0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }
#endif""")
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
        emit(d, ph);
      }
    }
#endif
#ifdef BPIPE
    if (ph == 0) *reinterpret_cast<volatile int*>(&S.p0last) = n - 1;  // phase 0's last unit is emitted
#endif
  }""")
# --- stage_mma: optional pipelined B loads after each granule -----------------------------------------------------------
rep("""__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                          float (&acc)[4], uint32_t pb0 = 0, uint32_t pp0 = 0, uint32_t pb1 = 0,
                                          uint32_t pp1 = 0, uint32_t* pok = nullptr) {""", """__device__ __forceinline__ void stage_mma(const unsigned char* st_smem, int warp, int lane, const uint4 (&bq)[8][2],
                                          float (&acc)[4], uint32_t pb0 = 0, uint32_t pp0 = 0, uint32_t pb1 = 0,
                                          uint32_t pp1 = 0, uint32_t* pok = nullptr, bool pf = false,
                                          const __nv_bfloat16* pfsrc = nullptr, bool pfv = false) {""")
rep_in_fn("__device__ __forceinline__ void stage_mma(const unsigned char*", """        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
#endif
      }
    }
  }
#ifdef ACC4""", """        mma16816((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
#endif
      }
    }
#ifdef BPIPE
    if (pf) {  // granule G's two B groups are done: the next run's rows for them (not waited for)
      uint4 (&bqw)[8][2] = const_cast<uint4 (&)[8][2]>(bq);
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const int j = 2 * G + jj;
        bqw[j][0] = pfv ? __ldcg(reinterpret_cast<const uint4*>(pfsrc + j * 64)) : make_uint4(0, 0, 0, 0);
        bqw[j][1] = pfv ? __ldcg(reinterpret_cast<const uint4*>(pfsrc + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      }
    }
#endif
  }
#ifdef ACC4""")
# --- load_b: pre (bq already holds the rows: check them first); returns whether rows were (re)loaded after a check --
rep("""__device__ __forceinline__ void load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
                                       uint4 (&bq)[8][2]) {""", """__device__ __forceinline__ bool load_b(const Params& p, Sched& S, const Desc& d, int warp, int lane,
                                       uint4 (&bq)[8][2], bool pre = false) {
  bool reloaded = false;""")
rep("""        bq[j][1] = v ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      }
    }
    return;
  }
#endif
  const bool valid = g < d.ncols;""", """        bq[j][1] = v ? __ldg(reinterpret_cast<const uint4*>(src + j * 64 + 8)) : make_uint4(0, 0, 0, 0);
      }
    }
    return false;
  }
#endif
  const bool valid = g < d.ncols;""")
rep("""    return;
#endif
#ifdef DBG_B5
    const unsigned long long b5t0 = gtime();
#endif""", """    return false;
#endif
#ifdef DBG_B5
    const unsigned long long b5t0 = gtime();
#endif""")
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
#ifdef BPIPE
        if (pre) {  // the rows are in bq already (pipelined): check them only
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
#ifdef BPIPE
      if (pre) reloaded = true;
      pre = false;  // stale pipelined rows: reload like a normal retry
#endif
#ifdef DBG_B
      if (warp == 0 && lane == 0) g_dbgb[blockIdx.x * 4 + 1]++;
#endif""")
# end of load_b: return reloaded (the kind-2 block ends after DBG_B5's closing #endif and the function's closing braces)
rep("""#ifdef DBG_B5
    if (warp == 0 && lane == 0) {
      const unsigned long long b5t2 = gtime();
      g_dbgb[blockIdx.x * 4 + 2] += (int)((b5t1 - b5t0) >> 4);
      g_dbgb[blockIdx.x * 4 + 3] += (int)((b5t2 - b5t1) >> 4);
      g_dbgb[blockIdx.x * 4 + 1] += 1;
    }
#endif
  }
}""", """#ifdef DBG_B5
    if (warp == 0 && lane == 0) {
      const unsigned long long b5t2 = gtime();
      g_dbgb[blockIdx.x * 4 + 2] += (int)((b5t1 - b5t0) >> 4);
      g_dbgb[blockIdx.x * 4 + 3] += (int)((b5t2 - b5t1) >> 4);
      g_dbgb[blockIdx.x * 4 + 1] += 1;
    }
#endif
  }
  return reloaded;
}""")
# --- consumer --------------------------------------------------------------------------------------------------------
rep("""      uint4 bq[8][2];
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif""", """      uint4 bq[8][2];
#ifdef BPIPE
      int bq_key = -1;  // the W2 run whose rows the last unit loaded into bq (pipelined, not yet checked)
#endif
#ifdef EDISP
      int key_prev = edry ? (1 << 24) : -1, tok_prev = -2;  // the dry unit loads no B fragments
#else
      int key_prev = -1, tok_prev = -2;
#endif""")
rep("""#ifdef DBG_ONEB  // timing bound (wrong results): B reloaded only when the phase changes, never at an expert switch
        const int key = d.kind << 24;
#else
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
#endif""", """#ifdef DBG_ONEB  // timing bound (wrong results): B reloaded only when the phase changes, never at an expert switch
        const int key = d.kind << 24;
#else
        const int key = (d.kind << 24) | (d.e << 16) | d.col0;
#endif
#ifdef BPIPE
        bool verify = false;  // bq came from the previous unit's pipelined load: check it after the MMAs
#endif""")
rep("""          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#ifdef A16S""", """#ifdef BPIPE
          if (d.kind == 2 && key == bq_key) verify = true;
          else
#endif
          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#ifdef BPIPE
          bq_key = -1;
#endif
#endif
#ifdef A16S""")
rep("""#else
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#ifdef EDISP
        if (edry) break;
#endif""", """#else
#ifdef BPIPE
        {
          // the next unit's W2 rows into bq after each granule, when the producer says the next unit starts another
          // W2 run (descriptor hint, or this is the CTA's last phase-0 unit: the handoff)
          bool pf = false, pfv = false;
          const __nv_bfloat16* pfsrc = p.inter;
          int pfkey = -1;
          if (!verify) {
            unsigned nk = (unsigned)d.boff;
            if (n == *reinterpret_cast<volatile int*>(&S.p0last)) nk = (unsigned)*reinterpret_cast<volatile int*>(&S.bdbh1);
            if (nk != 0u) {
              const int ne = (int)((nk >> 22) & 63u), ncol0 = (int)((nk >> 6) & 0xFFFFu), nnc = (int)(nk & 63u);
              const int nkey = (2 << 24) | (ne << 16) | ncol0;
              if (nkey != key_prev) {
                const int g = lane >> 2, c = lane & 3;
                pfv = g < nnc;
                const int pair = pfv ? (int)S.pairs[S.off[ne] + ncol0 + g] : 0;
                pfsrc = p.inter + S.coff + (size_t)pair * HD + warp * KPW + 16 * c;
                pf = true;
                pfkey = nkey;
              }
            }
          }
          for (;;) {
            stage_mma(ring + slot * STAGE, warp, lane, bq, acc, 0, 0, 0, 0, nullptr, pf, pfsrc, pfv);
            if (!verify) break;
            verify = false;
            if (!load_b(p, S, d, warp, lane, bq, true)) break;  // rows complete: done
#pragma unroll
            for (int k = 0; k < 4; k++) acc[k] = 0.f;  // a row was still unwritten: reloaded, run the unit again
          }
          if (pf) {  // bq now holds the next run's rows: force the next unit through the key-change block
            bq_key = pfkey;
            key_prev = -1;
            tok_prev = -2;
          }
        }
#else
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#endif
#ifdef EDISP
        if (edry) break;
#endif""")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
