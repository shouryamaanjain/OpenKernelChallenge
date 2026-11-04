"""v483: XUP also for TN 16 at S 10 (T 9-16, d16): x slots 42 (TN 16: 2 KB each; 228.9 KB smem incl. the S 10 ring).
Knob _XUP16 (prew bit 28 for 8 < T <= 16). Apply on top of v482. usage: python dev/build_v483.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


rep("constexpr int XG = 4, XSL = 48;   // v482 XUP: chunks per x copy, x slots",
    "constexpr int XG = 4, XSL = TN == 8 ? 48 : 42;   // v482 / v483 XUP: chunks per x copy, x slots")
rep("size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (XU ? 48 * BB + 16 : 0);",
    "size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (XU ? (TN == 8 ? 48 : 42) * BB + 16 : 0);")
rep("""if (xu_) wgemmc_launch<8, 8, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
""", """const bool xu16_ = ((prew >> 28) & 1) && TN == 16 && rs == nullptr && ssel == 0 && !deep_ && !((prew >> 20) & 1)
&& ((long)(N / 128) * (K / 64) + 131) / 132 + 6 <= 42 && K % 256 == 0;   // v483
if (xu16_) make_map_x3(&xm3, x.data_ptr(), T, K, TN, 4);
if (xu_) wgemmc_launch<8, 8, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else if (xu16_) wgemmc_launch<16, 10, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
""")
rep(" | ((1 << 28) if (_XUP and T <= 8) else 0)", " | ((1 << 28) if ((_XUP and T <= 8) or (_XUP16 and 8 < T <= 16)) else 0)")
j = s.index("\n_XUP = int(")
j = s.index("\n", j + 1)
s = s[:j + 1] + '_XUP16 = int(os.environ.get("MUSE_XUP16", "0"))   # v483: XUP for 8 < T <= 16 (S 10 ring)\n' + s[j + 1:]
open(out_f, "w").write(s)
print(out_f, len(s.encode()))
