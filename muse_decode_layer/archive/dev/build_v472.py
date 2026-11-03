"""v472: verify-full split picker's 4-CTA cluster capacity 62 -> 60. At B = 31 the (K 1, C 4) split needed exactly 62
4-CTA clusters, which did not fit in one wave (attention 471 vs 251 us at B = 30, layer 1.25x vs 1.8x); now B = 31 takes
(K 2, C 2). No scored shape changes (B 16 / 32 picks are not at the edge). usage: python dev/build_v472.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()
old = "_A_MAX_CLUSTERS = {16: 14, 8: 30, 4: 62, 2: 132, 1: 264}"
assert s.count(old) == 1
s = s.replace(old, "_A_MAX_CLUSTERS = {16: 14, 8: 30, 4: 60, 2: 132, 1: 264}   # v472: 62 x 4-CTA clusters (B = 31) ran in two waves")
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
