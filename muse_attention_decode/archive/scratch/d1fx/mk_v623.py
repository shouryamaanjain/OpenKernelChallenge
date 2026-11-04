# v623 = v622 + D1F T1D: 3-stage D1F instance (TLBW && FB slot, never instantiated before) whose prologue gathers tile 0 only and
# issues tile 1 after the query prep + a clock spin of p.hsu cycles (no wait for tile 0: tile-0 requests of every CTA get a
# head start in the DRAM queues; FB waited for tile 0 and lost). Host knob D1F_T1D = 0 off / 1..7 -> spin {0, 200, 400, 600,
# 1000, 1500, 2500} cycles (pt bits 18-20).
src = open("sub_v622.py").read()
def rep1(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
rep1("""  constexpr bool ADP = FB && D1F && L == 1 && STAGES == 6;   // adaptive depth (see the host knob D1F_ADP)
  constexpr bool FB1 = FB && !ADP;
""", """  constexpr bool ADP = FB && D1F && L == 1 && STAGES == 6;   // adaptive depth (see the host knob D1F_ADP)
  constexpr bool T1D = TLBW && FB && D1F && L == 1 && STAGES == 3;   // tile 1 issued after the query prep (host knob D1F_T1D)
  constexpr bool FB1 = FB && !ADP && !T1D;
""")
rep1("  if constexpr (TLBW) tlb_warm<false>(p, 1, 2, tid);", "  if constexpr (TLBW && !T1D) tlb_warm<false>(p, 1, 2, tid);")
rep1("  for (int tl = 0; tl < (D1S ? 2 : (FB1 ? 1 : (ADP ? 2 : STAGES - 1))); tl++) { issue_gather(tl, false); cp_commit(); }",
     "  for (int tl = 0; tl < (D1S ? 2 : ((FB1 || T1D) ? 1 : (ADP ? 2 : STAGES - 1))); tl++) { issue_gather(tl, false); cp_commit(); }")
rep1("""  csync();
  if (has_new) patch_new();
""", """  csync();
  if constexpr (T1D) {   // tile 1 now (the new rows are ready), after an optional spin
    if (p.hsu > 0) { long long c0, c1; asm volatile("mov.u64 %0, %%clock64;\\n" : "=l"(c0)); do { asm volatile("mov.u64 %0, %%clock64;\\n" : "=l"(c1)); } while (c1 - c0 < p.hsu); }
    issue_gather(1, true);
    cp_commit();
  }
  if (has_new) patch_new();
""")
# host: bits 18-20 -> T1D instance (3-stage D1F), spin cycles in p.hsu
rep1("  if (tcm && adp && l1st == 6 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0) {   // decode1 full, adaptive depth\n",
     "  if (tcm && ((pt_prefetch >> 18) & 7) && l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0) {   // decode1 full, T1D\n"
     "    kern = attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, true, false, true>;\n"
     "    const int spin_[8] = {0, 0, 200, 400, 600, 1000, 1500, 2500};\n"
     "    p.hsu = spin_[(pt_prefetch >> 18) & 7];\n"
     "  }\n"
     "  if (tcm && adp && l1st == 6 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0) {   // decode1 full, adaptive depth\n")
rep1("D1F_PAD = False           # diagnostic: the 3-stage D1F launch requests the 6-slot ring's shared memory (bit 14)\n",
     "D1F_PAD = False           # diagnostic: the 3-stage D1F launch requests the 6-slot ring's shared memory (bit 14)\n"
     "D1F_T1D = 0               # decode1 full (3-stage D1F): tile 1 issued after the query prep; 1..7 = + spin {0, 200, 400, 600, 1000, 1500, 2500} cycles (bits 18-20)\n")
rep1("                  | (16384 if (D1F_PAD and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n",
     "                  | (16384 if (D1F_PAD and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n"
     "                  | (((D1F_T1D & 7) << 18) if (D1F_T1D and length == 1 and not cfg[\"window\"] and batch == 1 and K == D1F_K == 14 and C == D1F_C == 16 and hkv == 2 and page == 1 and not _d1fst) else 0)\n")
rep1('load_inline("muse_attn_v622"', 'load_inline("muse_attn_v623"')
open("sub_v623.py", "w").write(src)
print("wrote sub_v623.py")
