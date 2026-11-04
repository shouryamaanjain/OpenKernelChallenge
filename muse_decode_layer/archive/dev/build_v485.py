"""v485: XUP pooler instances with deeper rings at TN 8 (with one TMA copy per stage the ~8-copy cap no longer binds, so
depth may pay now): ssel 0 -> S 10, ssel 3 -> S 12 (smem 181 / 207 KB). Apply on top of v484. usage: python build_v485.py in out"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()
old = "const bool xu_ = ((prew >> 28) & 1) && TN == 8 && rs == nullptr && ssel == 1 && !deep_ && !((prew >> 20) & 1)"
assert s.count(old) == 1
s = s.replace(old, "const bool xu_ = ((prew >> 28) & 1) && TN == 8 && rs == nullptr && (ssel == 1 || ssel == 0 || ssel == 3) && !deep_ && !((prew >> 20) & 1)")
old = "if (xu_) wgemmc_launch<8, 8, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);"
assert s.count(old) == 1
args = "(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);"
s = s.replace(old, "if (xu_ && ssel == 0) wgemmc_launch<8, 10, false, true>" + args + "\nelse if (xu_ && ssel == 3) wgemmc_launch<8, 12, false, true>" + args + "\nelse if (xu_) wgemmc_launch<8, 8, false, true>" + args)
open(out_f, "w").write(s)
print(out_f, len(s.encode()))
