# v629 = v627 + D1F DT with a clock spin before the delayed tile (FB == 3, D1F only): D1F_DT = 2 / 3 / 4 -> spin 200 / 400 / 600
# SM cycles (host bits 19-20 -> p.hsu, free for D1F); D1F_DT = True / 1 stays the plain FB == 2 instance.
import sys
default = sys.argv[1] if len(sys.argv) > 1 else "False"
out = sys.argv[2] if len(sys.argv) > 2 else "sub_v629.py"
src = open("sub_v627.py").read()
def rep1(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:90])
    src = src.replace(old, new)
rep1("  if constexpr (FB == 2) {   // delayed second tile: every CTA's tile 0 is requested before any tile 1\n",
     "  if constexpr (FB == 2 || FB == 3) {   // delayed second tile: every CTA's tile 0 is requested before any tile 1\n"
     "    if constexpr (FB == 3) { long long c0, c1; asm volatile(\"mov.u64 %0, %%clock64;\\n\" : \"=l\"(c0)); do { asm volatile(\"mov.u64 %0, %%clock64;\\n\" : \"=l\"(c1)); } while (c1 - c0 < p.hsu); }\n")
rep1("    kern = attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, false, 2>;\n",
     "    kern = attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, false, 2>;\n"
     "  if (tcm && ((pt_prefetch >> 19) & 3) && l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0) {   // ... + spin (FB == 3)\n"
     "    kern = attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, false, 3>;\n"
     "    p.hsu = 200 * (int)((pt_prefetch >> 19) & 3);\n"
     "  }\n")
rep1("D1F_DT = False            # decode1 full (3-stage D1F): delayed second prologue tile (FB == 2; bit 18)\n",
     f"D1F_DT = {default}            # decode1 full (3-stage D1F): delayed second prologue tile (True: FB == 2, bit 18; 2 / 3 / 4: + spin 200 / 400 / 600 cycles, FB == 3, bits 19-20)\n")
rep1("                  | ((1 << 18) if (D1F_DT and length == 1 and not cfg[\"window\"] and batch == 1 and K == D1F_K == 14 and C == D1F_C == 16 and hkv == 2 and page == 1) else 0)\n",
     "                  | (((1 << 18) if D1F_DT in (True, 1) else (((int(D1F_DT) - 1) & 3) << 19)) if (D1F_DT and length == 1 and not cfg[\"window\"] and batch == 1 and K == D1F_K == 14 and C == D1F_C == 16 and hkv == 2 and page == 1) else 0)\n")
rep1('load_inline("muse_attn_v627"', 'load_inline("muse_attn_v629"')
open(out, "w").write(src)
print("wrote", out)
