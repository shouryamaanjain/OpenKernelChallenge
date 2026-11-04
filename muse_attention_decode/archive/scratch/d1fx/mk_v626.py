# v626 = v585 + D1F T1D only (clean final-candidate base): 3-stage D1F instance in the (TLBW && FB) template slot whose prologue
# gathers tile 0 only; tile 1 is issued after the query prep (+ a clock spin of p.hsu cycles), so every CTA's tile-0 requests
# get a head start in the DRAM queues. Knob D1F_T1D: 0 off (= v585), 1..7 -> spin {0, 200, 400, 600, 1000, 1500, 2500} cycles.
import sys
default = int(sys.argv[1]) if len(sys.argv) > 1 else 0
out = sys.argv[2] if len(sys.argv) > 2 else "sub_v626.py"
src = open("sub_v585.py").read()
def rep1(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
rep1("""__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {
  TOUCH_PARAMS();
""", """__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {
  TOUCH_PARAMS();
  constexpr bool T1D = TLBW && FB && D1F && L == 1 && STAGES == 3;   // tile 1 issued after the query prep (host knob D1F_T1D)
  constexpr bool FB1 = FB && !T1D;
""")
rep1("  if constexpr (TLBW) tlb_warm<false>(p, 1, 2, tid);", "  if constexpr (TLBW && !T1D) tlb_warm<false>(p, 1, 2, tid);")
rep1("  for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }",
     "  for (int tl = 0; tl < (D1S ? 2 : ((FB1 || T1D) ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }")
rep1("    if (FB && it == 0) cp_wait<0>(); else cp_wait<STAGES - 2>();", "    if (FB1 && it == 0) cp_wait<0>(); else cp_wait<STAGES - 2>();")
rep1("    if (FB && it == 0) {   // the prologue gathered tile 0 only: tiles 1..STAGES-2 now, one group each",
     "    if (FB1 && it == 0) {   // the prologue gathered tile 0 only: tiles 1..STAGES-2 now, one group each")
rep1("""  csync();
  if (has_new) patch_new();
""", """  csync();
  if constexpr (T1D) {   // tile 1 now (the new rows are ready), after an optional spin: every CTA's tile-0 requests go first
    if (p.hsu > 0) { long long c0, c1; asm volatile("mov.u64 %0, %%clock64;\\n" : "=l"(c0)); do { asm volatile("mov.u64 %0, %%clock64;\\n" : "=l"(c1)); } while (c1 - c0 < p.hsu); }
    issue_gather(1, true);
    cp_commit();
  }
  if (has_new) patch_new();
""")
anchor = "  if (pt_prefetch & 4194304) {   // one KV head per CTA (q_len 1 sliding windows, <= 2 tiles per CTA)"
rep1(anchor,
     "  if (tcm && ((pt_prefetch >> 18) & 7) && l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0) {   // decode1 full, T1D\n"
     "    kern = attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, true, false, true>;\n"
     "    const int spin_[8] = {0, 0, 200, 400, 600, 1000, 1500, 2500};\n"
     "    p.hsu = spin_[(pt_prefetch >> 18) & 7];   // (D1F has no hidden sort: p.hsu is free)\n"
     "  }\n" + anchor)
rep1("D1F_K, D1F_C = 14, 16     # q_len 1 full attention, batch 1\n",
     "D1F_K, D1F_C = 14, 16     # q_len 1 full attention, batch 1\n"
     f"D1F_T1D = {default}               # decode1 full (3-stage D1F): tile 1 issued after the query prep; 1..7 = + spin {{0, 200, 400, 600, 1000, 1500, 2500}} cycles (bits 18-20)\n")
rep1("                  | ((1 << 60) if (D1F_FB and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n",
     "                  | ((1 << 60) if (D1F_FB and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n"
     "                  | (((D1F_T1D & 7) << 18) if (D1F_T1D and length == 1 and not cfg[\"window\"] and batch == 1 and K == D1F_K == 14 and C == D1F_C == 16 and hkv == 2 and page == 1) else 0)\n")
rep1('load_inline("muse_attn_v582"', 'load_inline("muse_attn_v626"')
open(out, "w").write(src)
print("wrote", out, "D1F_T1D default", default)
