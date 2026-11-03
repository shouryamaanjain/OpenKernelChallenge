"""v449 LTS: the decode (L = 1) attention's o-proj trigger point per layer type: _A_LTRIG for full layers (2 = after the
attention's PDL wait), _A_LTRIG_SW for sliding ones (1 = before the wait: the o-proj grid launches during the qkv GEMV and
its paced prefetch starts as soon as the qkv CTAs leave; local ab253: LTRIG 1 d1s +1.2%, d1f -0.5%).
usage: python dev/build_v449.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


rep("((_A_LTRIG << 20) if L == 1 else 0)", "(((_A_LTRIG_SW if window else _A_LTRIG) << 20) if L == 1 else 0)")
rep("_A_LTRIG = 2\n", "_A_LTRIG = 2\n_A_LTRIG_SW = int(os.environ.get(\"MUSE_A_LTRIG_SW\", \"2\"))   # v449: sliding-layer trigger point (1 = before the wait)\n")
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
