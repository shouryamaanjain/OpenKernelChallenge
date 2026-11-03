"""v451 OS4: o-proj (plain wgemm) at T 9..32 without a grid on a 4-stage ring (~83 / ~100 KB smem at TN 16 / 32 instead of
~120 / ~138 KB) so its CTAs can sit beside the sliding attention's CTAs and prefetch during it. Host switch: bit 8 of the
cdr_set word (knob _OS4).  usage: python dev/build_v451.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


args = "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);"
rep(f"else if (TN == 16) wgemm_launch<16, 6>{args}", f"else if (TN == 16) {{ if ((g_cdr >> 8) & 1) wgemm_launch<16, 4>{args} else wgemm_launch<16, 6>{args} }}   // v451 OS4")
rep(f"else if (TN == 24) wgemm_launch<24, 6>{args}", f"else if (TN == 24) {{ if ((g_cdr >> 8) & 1) wgemm_launch<24, 4>{args} else wgemm_launch<24, 6>{args} }}")
rep(f"else wgemm_launch<32, 6>{args}\n}}\nvoid wgemmw(", f"else {{ if ((g_cdr >> 8) & 1) wgemm_launch<32, 4>{args} else wgemm_launch<32, 6>{args} }}\n}}\nvoid wgemmw(")
rep("| ((_UNPACE & 3) << 1))   # v448", "| ((_UNPACE & 3) << 1) | ((_OS4 & 1) << 8))   # v451: bit 8 = OS4; v448")
rep('_UNPACE = int(os.environ.get("MUSE_UNPACE", ', '_OS4 = int(os.environ.get("MUSE_OS4", "0"))   # v451: 4-stage o-proj ring at T 9..32\n_UNPACE = int(os.environ.get("MUSE_UNPACE", ')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
