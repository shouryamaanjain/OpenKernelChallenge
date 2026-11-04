# v621 = v620 + D1F ADP (adaptive depth): attn_kernel<1, 6, ..., D1F, ..., FB = true> = 6-slot ring with the 3-stage
# schedule (2 tiles in flight); a CTA whose tile 0 landed more than THR SM cycles after its entry (late in the startup
# burst's DRAM service order) issues ALL its remaining tiles at once (ntiles <= 6 only). Host knob D1F_ADP = 0 (off) / 1..7:
# THR = {1: 0, 2: 2000, 3: 3000, 4: 4000, 5: 5000, 6: 6000, 7: never} cycles, passed in p.hsu (unused by D1F), pt bits 7-9.
src = open("sub_v620.py").read()
def rep1(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
# kernel: ADP constants + entry clock
rep1("""__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {
  TOUCH_PARAMS();
""", """__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {
  TOUCH_PARAMS();
  constexpr bool ADP = FB && D1F && L == 1 && STAGES == 6;   // adaptive depth (see the host knob D1F_ADP)
  constexpr bool FB1 = FB && !ADP;
  long long adp_t0 = 0;
  if constexpr (ADP) asm volatile("mov.u64 %0, %%clock64;\\n" : "=l"(adp_t0));
""")
rep1("  for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }",
     "  for (int tl = 0; tl < (D1S ? 2 : (FB1 ? 1 : (ADP ? 2 : STAGES - 1))); tl++) { issue_gather(tl, false); cp_commit(); }")
rep1("    if (FB && it == 0) cp_wait<0>(); else cp_wait<STAGES - 2>();", "    if (FB1 && it == 0) cp_wait<0>(); else cp_wait<STAGES - 2>();")
rep1("    if (FB && it == 0) {   // the prologue gathered tile 0 only: tiles 1..STAGES-2 now, one group each",
     "    if (FB1 && it == 0) {   // the prologue gathered tile 0 only: tiles 1..STAGES-2 now, one group each")
# the ADP loop (before the generic loop)
rep1("""      else tile_l1<4>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 0, g, t);
    }
  } else
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {""", """      else tile_l1<4>(tiles + (tl % STAGES) * TILE * 256, pos0, p0, p1, need_mask, qb, a1, cs, h, 0, g, t);
    }
  } else if constexpr (ADP) {   // 3-stage schedule in a 6-slot ring; late CTAs (tile 0 after p.hsu cycles) issue every remaining tile
    int ngr = 2;                 // cp.async groups committed: tile t's gathers are group t
    bool deep = false;
    #pragma unroll 1
    for (int it = 0; it < ntiles; it++) {
      const int pend = ngr - (it + 1);
      if (pend <= 0) cp_wait<0>(); else if (pend == 1) cp_wait<1>(); else if (pend == 2) cp_wait<2>(); else if (pend == 3) cp_wait<3>(); else cp_wait<4>();
      if (it == 0 && tid == 0) {
        long long tn;
        asm volatile("mov.u64 %0, %%clock64;\\n" : "=l"(tn));
        s_flag[1] = (ntiles <= STAGES && tn - adp_t0 > (long long)(unsigned)p.hsu) ? 1 : 0;
      }
      csync();   // tile it landed everywhere (and the depth decision is visible)
      if (it == 0) deep = s_flag[1] != 0;
      if (deep) {
        if (it == 0) {
          for (int tl = 2; tl < ntiles; tl++) { issue_gather(tl, true); cp_commit(); }
          ngr = max(ngr, ntiles);
        }
      } else {
        issue_gather(it + 2, true);
        issue_idx(it + 2 * STAGES - 1);
        cp_commit();
        ngr++;
      }
      const uint8_t* tile = tiles + (it % STAGES) * TILE * 256;
      const int pos0 = p0 + it * TILE;
      const bool need_mask = (pos0 + TILE > safe_hi) || (pos0 < safe_lo);
      tile_l1<2, SP1>(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (warp >> 1), g, t);
    }
  } else
  #pragma unroll 1
  for (int it = 0; it < ntiles; it++) {""")
# host dispatch: bits 7-9 -> ADP instance, 6-slot ring, threshold in p.hsu
rep1("const int l1st = (pt_prefetch & 8192) ? 2 : (pt_prefetch & 1024) ? 3 : (pt_prefetch & 4096) ? 6 : ((pt_prefetch & 1073741824) ? 5 : STAGES);",
     "const int adp = (int)((pt_prefetch >> 7) & 7);   // D1F_ADP level (6-slot ring)\n"
     "  const int l1st = (pt_prefetch & 8192) ? 2 : (pt_prefetch & 1024) ? 3 : ((pt_prefetch & 4096) || adp) ? 6 : ((pt_prefetch & 1073741824) ? 5 : STAGES);")
rep1("    kern = l1st == 4 ? attn_kernel<1, 4, true, false, false, false, true> : l1st == 5 ? attn_kernel<1, 5, true, false, false, false, true> : attn_kernel<1, 6, true, false, false, false, true>;\n",
     "    kern = l1st == 4 ? attn_kernel<1, 4, true, false, false, false, true> : l1st == 5 ? attn_kernel<1, 5, true, false, false, false, true> : attn_kernel<1, 6, true, false, false, false, true>;\n"
     "  if (tcm && adp && l1st == 6 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0) {   // decode1 full, adaptive depth\n"
     "    kern = attn_kernel<1, 6, true, false, false, false, true, 0, 0, false, false, false, true>;\n"
     "    const int thr_[8] = {0, 0, 2000, 3000, 4000, 5000, 6000, 1 << 30};\n"
     "    p.hsu = thr_[adp];\n"
     "  }\n")
# host knob + flags
rep1("D1F_ST = 3                # decode1 full (D1F) tile ring depth: 3 (default), 4, 5 (bit 30) or 6 (bit 12)\n",
     "D1F_ST = 3                # decode1 full (D1F) tile ring depth: 3 (default), 4, 5 (bit 30) or 6 (bit 12)\n"
     "D1F_ADP = 0               # decode1 full (D1F) adaptive depth: 0 off; 1..7 = late threshold {0, 2000, 3000, 4000, 5000, 6000, never} cycles (bits 7-9)\n")
rep1("    _d1fst = (D1F_ST in (4, 5, 6) and length == 1",
     "    _d1fst = ((D1F_ST in (4, 5, 6) or D1F_ADP in (1, 2, 3, 4, 5, 6, 7)) and length == 1")
rep1("                  | ({5: 1073741824, 6: 4096}.get(D1F_ST, 0) if _d1fst else 0)\n",
     "                  | ((({5: 1073741824, 6: 4096}.get(D1F_ST, 0)) if not D1F_ADP else ((D1F_ADP & 7) << 7)) if _d1fst else 0)\n")
rep1('load_inline("muse_attn_v620"', 'load_inline("muse_attn_v621"')
open("sub_v621.py", "w").write(src)
print("wrote sub_v621.py")
