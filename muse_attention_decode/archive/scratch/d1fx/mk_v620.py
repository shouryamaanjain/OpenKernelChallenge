# v620 = v585 + D1F_ST: decode1-full (attn_kernel D1F) ring depth 4 / 5 / 6 (default 3 = v585, launch args unchanged).
#   4: no bit 10 (l1st = STAGES = 4); 5: bit 30 (l1st = 5); 6: new bit 12 (l1st = 6). New D1F instances (tcm only).
import re, sys
src = open("sub_v585.py").read()
def rep1(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:80])
    src = src.replace(old, new)
# l1st selection: bit 12 -> 6 stages (only set by D1F_ST = 6)
rep1("const int l1st = (pt_prefetch & 8192) ? 2 : (pt_prefetch & 1024) ? 3 : ((pt_prefetch & 1073741824) ? 5 : STAGES);",
     "const int l1st = (pt_prefetch & 8192) ? 2 : (pt_prefetch & 1024) ? 3 : (pt_prefetch & 4096) ? 6 : ((pt_prefetch & 1073741824) ? 5 : STAGES);")
# D1F instances for 4 / 5 / 6 stages (after the 3-stage D1F selection)
anchor = "  if (pt_prefetch & 4194304) {   // one KV head per CTA (q_len 1 sliding windows, <= 2 tiles per CTA)"
rep1(anchor,
     "  if (tcm && (l1st == 4 || l1st == 5 || l1st == 6) && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full, D1F_ST 4 / 5 / 6\n"
     "    kern = l1st == 4 ? attn_kernel<1, 4, true, false, false, false, true> : l1st == 5 ? attn_kernel<1, 5, true, false, false, false, true> : attn_kernel<1, 6, true, false, false, false, true>;\n"
     + anchor)
# host knob
rep1("D1F_K, D1F_C = 14, 16     # q_len 1 full attention, batch 1\n",
     "D1F_K, D1F_C = 14, 16     # q_len 1 full attention, batch 1\nD1F_ST = 3                # decode1 full (D1F) tile ring depth: 3 (default), 4, 5 (bit 30) or 6 (bit 12)\n")
# flags: bit 10 (3-stage) off for the D1F launch when D1F_ST != 3; bit 30 / bit 12 for 5 / 6
rep1("                  | (1024 if (length == 1 and not cfg[\"window\"] and SHALLOW_L1) else 0)\n",
     "                  | (1024 if (length == 1 and not cfg[\"window\"] and SHALLOW_L1 and not _d1fst) else 0)\n"
     "                  | ({5: 1073741824, 6: 4096}.get(D1F_ST, 0) if _d1fst else 0)\n")
rep1("    chunk = -(-max_pages * page // (K * C)) if not cfg[\"window\"] else 0\n    _module().run(",
     "    chunk = -(-max_pages * page // (K * C)) if not cfg[\"window\"] else 0\n"
     "    _d1fst = (D1F_ST in (4, 5, 6) and length == 1 and not cfg[\"window\"] and batch == 1 and K == D1F_K == 14 and C == D1F_C == 16\n"
     "              and hkv == 2 and page == 1 and -(-chunk // 64) * 64 < 2048)   # D1F ring depth (unsorted D1F chunks only)\n"
     "    _module().run(")
src = src.replace("# okc: problem=muse_attention_decode\n", "# okc: problem=muse_attention_decode\n", 1)
rep1('load_inline("muse_attn_v582"', 'load_inline("muse_attn_v620"')
open("sub_v620.py", "w").write(src)
print("wrote sub_v620.py")
