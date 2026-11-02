"""v397 = v391 + PSS16 (v395 without the v394 LFP code) (knob _PSS16): the 8 < T <= 32 pooler+router wgemmc with a smaller stage ring (ssel 2 -> S 6,
ssel 3 -> S 4) so its CTAs fit beside the T 16 / 32 o-proj (wgemm 6 stages) and start their pre-wait prefetch earlier
(local TL: at d32 s the S-10 pooler CTAs only start after the o-proj's exit, 2.4 us before bnd4 ends).
usage: python dev/build_v397.py sub_v391.py sub_v397.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


A = "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);"
s = rep(s, "else if (TN == 16) wgemmc_launch<16, 10>" + A,
        "else if (TN == 16 && ssel == 2) wgemmc_launch<16, 6>" + A + "\nelse if (TN == 16 && ssel == 3) wgemmc_launch<16, 4>" + A
        + "\nelse if (TN == 16) wgemmc_launch<16, 10>" + A)
s = rep(s, "else wgemmc_launch<32, 10>" + A,
        "else if (TN == 32 && ssel == 2) wgemmc_launch<32, 6>" + A + "\nelse if (TN == 32 && ssel == 3) wgemmc_launch<32, 4>" + A
        + "\nelse wgemmc_launch<32, 10>" + A)
s = rep(s, "((_PSS if T <= 8 else 0) << 16)", "((_PSS if T <= 8 else (((_PSS16 >> 2) & 3) if T <= 16 else (_PSS16 & 3))) << 16)")
s = rep(s, '_PSS = int(os.environ.get("MUSE_PSS", "1"))', '_PSS = int(os.environ.get("MUSE_PSS", "1"))\n_PSS16 = int(os.environ.get("MUSE_PSS16", "0"))   # v395: pooler ring for 16 < T <= 32 (bits 0-1) / 8 < T <= 16 (bits 2-3): 2 = S 6, 3 = S 4')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
