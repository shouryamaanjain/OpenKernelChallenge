# v625 = v623 + T1D for the 4-stage D1F too (prologue tile 0; tiles 1, 2 after the query prep): D1F_T1D with D1F_ST = 4.
src = open("sub_v623.py").read()
def rep1(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
rep1("  constexpr bool T1D = TLBW && FB && D1F && L == 1 && STAGES == 3;   // tile 1 issued after the query prep (host knob D1F_T1D)\n",
     "  constexpr bool T1D = TLBW && FB && D1F && L == 1 && (STAGES == 3 || STAGES == 4);   // tiles 1..STAGES-2 issued after the query prep (D1F_T1D)\n")
rep1("""    issue_gather(1, true);
    cp_commit();
  }
  if (has_new) patch_new();
""", """    for (int tl = 1; tl < STAGES - 1; tl++) { issue_gather(tl, true); cp_commit(); }
  }
  if (has_new) patch_new();
""")
# host: T1D also with the 4-stage D1F (l1st 4)
rep1("    kern = l1st == 4 ? attn_kernel<1, 4, true, false, false, false, true> : l1st == 5 ? attn_kernel<1, 5, true, false, false, false, true> : attn_kernel<1, 6, true, false, false, false, true>;\n",
     "    kern = l1st == 4 ? (((pt_prefetch >> 18) & 7) ? attn_kernel<1, 4, true, false, false, false, true, 0, 0, false, true, false, true> : attn_kernel<1, 4, true, false, false, false, true>) : l1st == 5 ? attn_kernel<1, 5, true, false, false, false, true> : attn_kernel<1, 6, true, false, false, false, true>;\n"
     "  if (tcm && l1st == 4 && ((pt_prefetch >> 18) & 7) && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0) {\n"
     "    const int spin4_[8] = {0, 0, 200, 400, 600, 1000, 1500, 2500};\n"
     "    p.hsu = spin4_[(pt_prefetch >> 18) & 7];\n"
     "  }\n")
rep1("                  | (((D1F_T1D & 7) << 18) if (D1F_T1D and length == 1 and not cfg[\"window\"] and batch == 1 and K == D1F_K == 14 and C == D1F_C == 16 and hkv == 2 and page == 1 and not _d1fst) else 0)\n",
     "                  | (((D1F_T1D & 7) << 18) if (D1F_T1D and length == 1 and not cfg[\"window\"] and batch == 1 and K == D1F_K == 14 and C == D1F_C == 16 and hkv == 2 and page == 1 and (not _d1fst or (D1F_ST == 4 and not D1F_ADP))) else 0)\n")
rep1('load_inline("muse_attn_v623"', 'load_inline("muse_attn_v625"')
open("sub_v625.py", "w").write(src)
print("wrote sub_v625.py")
