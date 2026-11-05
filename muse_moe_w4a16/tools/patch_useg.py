"""Patch (after patch_dbg2) the external WGS kernel with per-segment stamps under OKC_DEBUG && OKC_USEG: thread 0 of each
consumer warpgroup records, for each of its first 16 segments (a unit's stage range on this CTA), at
dbg[G * 40 + ((cta * 4 + wg) * 16 + i) * 8 + f]:
  f0 entry, f1 first stage's weight + x barriers passed, f2 all stages' wgmma retired, f3 epilogue / fixup adds done,
  f4 info = PB << 24 | NTT << 16 | (s1 - s0) << 8 | split, f5 the previous segment's deferred flush start (inside this
  segment's first stage; 0 if none), f6 unit u | flushed kind << 20, f7 flush end.
usage: python tools/patch_useg.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#define DBG2(k) do {",
    "#ifndef OKC_USEG\n#define OKC_USEG 0\n#endif\n"
    "#define USEG(i, f, v) do { if (OKC_DEBUG && OKC_USEG && p.dbg && (i) < 16) "
    "p.dbg[gridDim.x * 40 + ((size_t)(blockIdx.x * 4 + wg) * 16 + (i)) * 8 + (f)] = (v); } while (0)\n"
    "#define DBG2(k) do {")
rep("  int wglast[4];      // WGS: this warpgroup completed a split unit\n",
    "  int wglast[4];      // WGS: this warpgroup completed a split unit\n  int useg[4];        // USEG: segments started per warpgroup\n")
rep("    S.seq = 0;\n    S.fseq = 0;\n", "    S.seq = 0;\n    S.fseq = 0;\n    for (int w = 0; w < 4; ++w) S.useg[w] = 0;\n")
# entry stamp + segment index (thread 0 of the warpgroup only)
rep("  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)\n",
    "  float d[WGS_NT][4];  // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)\n"
    "  int segi = 99;\n"
    "  if (OKC_DEBUG && OKC_USEG && wt == 0) {\n"
    "    segi = S.useg[wg]; S.useg[wg] = segi + 1;\n"
    "    USEG(segi, 0, gtimer());\n"
    "    USEG(segi, 4, (unsigned long long)((PB ? 1 : 0) << 24 | NTT << 16 | (s1 - s0) << 8 | (slot >= 0 ? 1 : 0)));\n"
    "    USEG(segi, 6, (unsigned long long)u);\n"
    "  }\n")
rep("    if (seq == 0 && threadIdx.x == 0) DBG2(7);\n",
    "    if (seq == 0 && threadIdx.x == 0) DBG2(7);\n    if (FIRST && OKC_USEG && wt == 0) USEG(segi, 1, gtimer());\n")
rep("        if (FIRST && ci == OKC_WGSFCI && pd.kind) wgs_flush<PB>(p, S, pd);\n",
    "        if (FIRST && ci == OKC_WGSFCI && pd.kind) {\n"
    "          if (OKC_USEG && wt == 0) { USEG(segi, 5, gtimer()); USEG(segi, 6, (unsigned long long)u | ((unsigned long long)pd.kind << 20)); }\n"
    "          wgs_flush<PB>(p, S, pd);\n"
    "          if (OKC_USEG && wt == 0) USEG(segi, 7, gtimer());\n        }\n")
rep("  wg_wait<0>();\n  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n",
    "  wg_wait<0>();\n  if (OKC_USEG && wt == 0) USEG(segi, 2, gtimer());\n  if (lane == 0) mbar_arrive1(S.bars + BX_E + prev);\n")
rep("    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\n    return;\n",
    "    pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};\n"
    "    if (OKC_USEG && wt == 0) USEG(segi, 3, gtimer());\n    return;\n")
rep("  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\n",
    "  for (int nt = 0; nt < NTT; ++nt) wgs_epi_tile<PB>(p, S, j, r16, nt, d[nt]);\n"
    "  if (OKC_USEG && wt == 0) USEG(segi, 3, gtimer());\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
