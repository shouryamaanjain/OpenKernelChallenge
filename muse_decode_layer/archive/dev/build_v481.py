"""v481 XSKIP (DIAGNOSTIC, wrong results when on): wgemmc's post-wait producer stops issuing the per-stage x-tile TMA after the
first ring cycle (the slot keeps an older x tile), halving the TMA copies per stage. Tests the proj session's ~8-outstanding-
copies-per-SM cap on the pooler stream. prew bit 19, knob _XSKIP. Apply on top of v480. usage: python dev/build_v481.py in out"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()
a = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
b = s.index("static void wgemmc_launch(", a)
body = s[a:b]
old = ("mbar_expect_tx(fb, CT_BYTES + TN * 128);\nbulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);\n"
       "tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);\n")
assert body.count(old) == 1, body.count(old)
new = ("const bool xs_ = ((prew >> 19) & 1) && i >= S;   // v481 XSKIP (diagnostic)\n"
       "mbar_expect_tx(fb, CT_BYTES + (xs_ ? 0 : TN * 128));\nbulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * CT_GSTRIDE, CT_BYTES, fb);\n"
       "if (!xs_) tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);\n")
body = body.replace(old, new)
s = s[:a] + body + s[b:]
old_py = " | ((_PPF & 15) << 24)"
assert s.count(old_py) == 1
s = s.replace(old_py, old_py + " | ((_XSKIP & 1) << 19)")
j = s.index("\n_PPF = int(")
j = s.index("\n", j + 1)
s = s[:j + 1] + '_XSKIP = int(os.environ.get("MUSE_XSKIP", "0"))   # v481: DIAGNOSTIC pooler x-tile skip (wrong results)\n' + s[j + 1:]
open(out_f, "w").write(s)
print(out_f, len(s.encode()))
