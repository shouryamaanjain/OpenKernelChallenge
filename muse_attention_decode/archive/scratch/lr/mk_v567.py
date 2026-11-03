# v567 = v563 + BALQ boundary gap (attn8bq template int BG): every request's tile count is padded by BG virtual tiles in the
# balanced assignment, so the cluster that switches requests (pre-segment + primary: a second segment prologue, ~3 us on the
# H200 per probe44) gets ~BG fewer real tiles. Real tiles are split between the cluster's two ranks; nfl (CTAs flushing a
# request's tail) counts the flushing cluster's REAL tiles; requires tpc > BG. Host bits 2-3 (Q_BAL_GAP 0 / 8 / 12 / 16).
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v563.py").read()
def rep1(t, old, new, n=1):
    c = t.count(old); assert c == n, (c, n, old[:100]); return t.replace(old, new)
s = rep1(s, "template <int CREG, bool E2B = false, int QPDT = QPD, bool PIPE = false, bool SPEC = false>   // QPDT: gather prefetch distance; E2B: attn8q's E2 epilogue",
            "template <int CREG, bool E2B = false, int QPDT = QPD, bool PIPE = false, bool SPEC = false, int BG = 0>   // BG: virtual gap tiles per request boundary; QPDT: gather prefetch distance; E2B: attn8q's E2 epilogue")
k0 = s.index("attn8bq_kernel(Params p, int chunk) {")
old = """  const int nt_l = lane < B ? (s_l + L + TILE - 1) / TILE : 0;
  int inc = nt_l;"""
new = """  const int ntr_l = lane < B ? (s_l + L + TILE - 1) / TILE : 0;   // real tiles
  const int nt_l = BG ? (lane < B ? ntr_l + BG : 0) : ntr_l;       // + BG virtual gap tiles (BG = 0: the same)
  int inc = nt_l;"""
i = s.index(old, k0); s = s[:i] + new + s[i + len(old):]
old = """  if (mint >= tpc) {
    const int c0 = ci * tpc, c1 = min(c0 + tpc, T);"""
new = """  if (mint >= tpc && (BG == 0 || tpc > BG)) {
    const int c0 = ci * tpc, c1 = min(c0 + tpc, T);"""
i = s.index(old, k0); s = s[:i] + new + s[i + len(old):]
old = """      const int na = span ? inca - c0 : 0, np = span ? c1 - inca : c1 - c0;
      const int alo = c0 - fa, plo = span ? 0 : c0 - fa;
      const int na0 = (na + 1) >> 1, np0 = np >> 1;
      const int a0 = alo + (rank ? na0 : 0), a1 = alo + (rank ? na : na0);
      const int b0 = plo + (rank ? np0 : 0), b1 = plo + (rank ? np : np0);"""
new = """      const int nav = span ? inca - c0 : 0, npv = span ? c1 - inca : c1 - c0;   // virtual tiles (incl. gap tiles)
      const int alo = c0 - fa, plo = span ? 0 : c0 - fa;
      // real tiles of each segment (BG > 0: the gap tiles at a request's end hold no keys); split between the ranks
      const int na = BG ? (span ? max(0, min(alo + nav, __shfl_sync(0xffffffffu, ntr_l, ra)) - alo) : 0) : nav;
      const int np = BG ? max(0, min(plo + npv, __shfl_sync(0xffffffffu, ntr_l, rb)) - plo) : npv;
      const int na0 = (na + 1) >> 1, np0 = np >> 1;
      const int a0 = alo + (rank ? na0 : 0), a1 = alo + (rank ? na : na0);
      const int b0 = plo + (rank ? np0 : 0), b1 = plo + (rank ? np : np0);"""
i = s.index(old, k0); s = s[:i] + new + s[i + len(old):]
old = """      if (eb < T && eb % tpc != 0) nfl = (eb - (eb - 1) / tpc * tpc) >= 2 ? 2 : 1;"""
new = """      if (eb < T && eb % tpc != 0) {
        if constexpr (BG == 0) nfl = (eb - (eb - 1) / tpc * tpc) >= 2 ? 2 : 1;
        else nfl = min(2, max(0, fb + __shfl_sync(0xffffffffu, ntr_l, rb) - (eb - 1) / tpc * tpc));   // the flushing cluster's real rb tiles
      }"""
i = s.index(old, k0); s = s[:i] + new + s[i + len(old):]
# host: bits 2-3 select the gap for the SPEC (non-PIPE) BALQ instance
old = "(((pt_prefetch >> 51) & 1) ? attn8bq_kernel<104, false, QPD, false, true> : attn8bq_kernel<104>)"
new = ("(((pt_prefetch >> 51) & 1) ? (((pt_prefetch >> 2) & 3) == 1 ? attn8bq_kernel<104, false, QPD, false, true, 8> : ((pt_prefetch >> 2) & 3) == 2 ? attn8bq_kernel<104, false, QPD, false, true, 12> : ((pt_prefetch >> 2) & 3) == 3 ? attn8bq_kernel<104, false, QPD, false, true, 16> : attn8bq_kernel<104, false, QPD, false, true>) : attn8bq_kernel<104>)")
s = rep1(s, old, new)
# python
s = rep1(s, "Q_BAL_NCL = 66          # clusters of 2 for BALQ (<= co-resident capacity)\n",
            "Q_BAL_NCL = 66          # clusters of 2 for BALQ (<= co-resident capacity)\n"
            "Q_BAL_GAP = 0           # BALQ virtual gap tiles per request boundary: 0 / 8 / 12 / 16 (host bits 2-3; SPEC instances)\n")
old = "                  | (((1 << 56) | ((min(Q_BAL_NCL, caps1.get(2, 0)) // 2) << 57)) if (Q_BAL and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_BAL_BATCHES"
assert s.count(old) == 1
s = s.replace(old, "                  | ((({8: 1, 12: 2, 16: 3}.get(Q_BAL_GAP, 0)) << 2) if (Q_BAL and ATTN8Q and length == 8 and not cfg[\"window\"] and batch in Q_BAL_BATCHES) else 0)\n" + old)
s = rep1(s, '"muse_attn_v563"', '"muse_attn_v567"')
open(D + "sub_v567.py", "w").write(s)
print("ok", len(s))
