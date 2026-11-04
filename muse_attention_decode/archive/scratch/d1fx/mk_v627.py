# v627 = sub_v586.py (a teammate's FB-int / SLIDE_DT) + D1F_DT: decode1 full (3-stage D1F) with the delayed second prologue tile
# (FB == 2): the prologue gathers tile 0 only; tile 1 follows the query prep, so every CTA's tile-0 requests reach the DRAM
# queues first (H100: d1f -0.2..-0.38 us as T1D in v623/v625; H200 A/B 80a10f8ccc3544a6). Host bit 18 (free on every path).
import sys
default = sys.argv[1] if len(sys.argv) > 1 else "False"
out = sys.argv[2] if len(sys.argv) > 2 else "sub_v627.py"
src = open("sub_v586.py").read()
def rep1(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
anchor = "  if (pt_prefetch & 4194304) {   // one KV head per CTA (q_len 1 sliding windows, <= 2 tiles per CTA)"
rep1(anchor,
     "  if (tcm && ((pt_prefetch >> 18) & 1) && l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full, delayed second tile (D1F_DT)\n"
     "    kern = attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, false, 2>;\n" + anchor)
rep1("D1F_K, D1F_C = 14, 16     # q_len 1 full attention, batch 1\n",
     "D1F_K, D1F_C = 14, 16     # q_len 1 full attention, batch 1\n"
     f"D1F_DT = {default}            # decode1 full (3-stage D1F): delayed second prologue tile (FB == 2; bit 18)\n")
rep1("                  | ((1 << 60) if (D1F_FB and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n",
     "                  | ((1 << 60) if (D1F_FB and length == 1 and not cfg[\"window\"] and batch == 1) else 0)\n"
     "                  | ((1 << 18) if (D1F_DT and length == 1 and not cfg[\"window\"] and batch == 1 and K == D1F_K == 14 and C == D1F_C == 16 and hkv == 2 and page == 1) else 0)\n")
rep1('load_inline("muse_attn_v586"', 'load_inline("muse_attn_v627"')
open(out, "w").write(src)
print("wrote", out, "D1F_DT default", default)
