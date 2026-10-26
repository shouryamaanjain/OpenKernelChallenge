"""v142 = v141 + a cluster override for the attention when the qkv split is on (q_len 1, batch 1): (Ka, Ca) = _QATT
(default 8 x 2). v140 H100 timeline: the d1 attention is one 16-CTA cluster (one GPC); with the gate GEMV's CTAs on
every GPC it could not be placed until gate CTAs left (attention 11.9 -> 21.4 us after qkv_a ended at 9.0)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v141.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v142.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v142"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


src = rep(src, """    nctr = B * 2 * Ca                         # attention counters (per request, kv head, cluster CTA)""",
          """    if _QSPLIT and _QATT and L == 1 and B == 1 and window and T <= GEMV_MAX_T:
        Ka, Ca = _QATT   # small clusters: placeable on SMs between the gate GEMV's CTAs
    nctr = B * 2 * Ca                         # attention counters (per request, kv head, cluster CTA)""")
src = rep(src, "_QGRID = int(", "_QATT = (8, 2)   # split mode, q_len 1, batch 1: attention (K clusters, C CTAs per cluster); None = default\n_QGRID = int(")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
