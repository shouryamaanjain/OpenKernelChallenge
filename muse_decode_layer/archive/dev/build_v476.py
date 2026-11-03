"""v476: wgemmc S 8 instances for TN 24 / 32 (ssel 1; T 17..32 pooler ring between PSS16's S 6 and the S 10 default).
_PSS16 bits 0-1 = 1 selects it. Apply on top of v475. usage: python dev/build_v476.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()
A = "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);"
old = "else if (TN == 24) wgemmc_launch<24, 10>" + A
assert s.count(old) == 1
s = s.replace(old, "else if (TN == 24 && ssel == 1) wgemmc_launch<24, 8>" + A + "\n" + old)
old = "else if (TN == 32 && ssel == 2) wgemmc_launch<32, 6>" + A
assert s.count(old) == 1
s = s.replace(old, "else if (TN == 32 && ssel == 1) wgemmc_launch<32, 8>" + A + "\n" + old)
open(out_f, "w").write(s)
print(out_f, len(s.encode()))
