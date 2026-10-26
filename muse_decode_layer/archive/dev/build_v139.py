"""v139 = v138 + sk18 instantiations with maxseg 3 (the 1280-row q,k,v instance has S = 80 strips < G = 132: q = 0, so
maxseg = 3; v134-v138 had only maxseg 4 and fell back to sk16 at m = 1, while the H200 tuner picks sk18 for m = 1)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v138.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v139.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v139"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


src = rep(src, "  SK18(4, 4, false) SK18(3, 4, false)\n", "  SK18(4, 4, false) SK18(3, 4, false) SK18(4, 3, false) SK18(3, 3, false)\n")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
