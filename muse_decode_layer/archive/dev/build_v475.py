"""v475 DEEP (H200 pooler ring depth): ab283 showed the pooler ring is latency-limited on the H200 (S 6 instead of S 8 at
T <= 8: d1 -3.9%, v1 -3.8%; S 6 instead of S 10 at T 9-16: d16 -2.8%). New wgemmc instances: TN 8 ssel 3 -> S 12,
TN 16 ssel 1 -> S 12, and prew bit 18 -> S 14 (TN 8 / 16; smem 201 / 220 KB). Knobs _PDEEP8 / _PDEEP16 (bit 18 for
T <= 8 / 9..16). Apply on top of v464 (PER). usage: python dev/build_v475.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


A = "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);"
rep("if (TN == 8 && ssel == 1) wgemmc_launch<8, 8>" + A,
    "const bool deep_ = (prew >> 18) & 1;   // v475\n"
    "if (TN == 8 && deep_) wgemmc_launch<8, 14>" + A + "\n"
    "else if (TN == 8 && ssel == 3) wgemmc_launch<8, 12>" + A + "\n"
    "else if (TN == 8 && ssel == 1) wgemmc_launch<8, 8>" + A)
rep("else if (TN == 16 && ssel == 2) wgemmc_launch<16, 6>" + A,
    "else if (TN == 16 && deep_) wgemmc_launch<16, 14>" + A + "\n"
    "else if (TN == 16 && ssel == 1) wgemmc_launch<16, 12>" + A + "\n"
    "else if (TN == 16 && ssel == 2) wgemmc_launch<16, 6>" + A)
rep("| ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22) | (_PER << 21)",
    "| ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22) | (_PER << 21) | (((_PDEEP8 if T <= 8 else _PDEEP16 if T <= 16 else 0) & 1) << 18)")
j = s.index("\n_PER = int(")
j = s.index("\n", j + 1)
s = s[:j + 1] + ('_PDEEP8 = int(os.environ.get("MUSE_PDEEP8", "0"))   # v475: pooler ring S 14 at T <= 8 (prew bit 18)\n'
                 '_PDEEP16 = int(os.environ.get("MUSE_PDEEP16", "0"))   # v475: pooler ring S 14 at 8 < T <= 16\n') + s[j + 1:]
open(out_f, "w").write(s)
print(out_f, len(s.encode()))
