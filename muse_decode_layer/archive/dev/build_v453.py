"""v453 O2X: with OS4 (v451, 4-stage ring at T 9..32), optionally launch 264 o-proj CTAs (2 per SM): 264 x 4 stages x 16 KB
= the whole 16.8 MB o-proj prefetched before the attention ends, and ~3.9 post-wait stages per CTA instead of ~7.8.
Host switch: bit 9 of the cdr_set word (knob _O2X).  usage: python dev/build_v453.py in.py out.py   (in = a v451 build)"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


for tn in (16, 24, 32):
    rep(f"if ((g_cdr >> 8) & 1) wgemm_launch<{tn}, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);",
        f"if ((g_cdr >> 8) & 1) wgemm_launch<{tn}, 4>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, ((g_cdr >> 9) & 1) ? 264 : 132);")
rep("| ((_OS4 & 1) << 8))   # v451", "| ((_OS4 & 1) << 8) | ((_O2X & 1) << 9))   # v453: bit 9 = 264 CTAs; v451")
rep('_OS4 = int(os.environ.get("MUSE_OS4", "0"))', '_O2X = int(os.environ.get("MUSE_O2X", "0"))   # v453: 264-CTA o-proj (with _OS4)\n_OS4 = int(os.environ.get("MUSE_OS4", "0"))')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
