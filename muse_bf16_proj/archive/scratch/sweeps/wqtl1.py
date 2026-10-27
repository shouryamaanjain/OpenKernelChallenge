# sweep wqtl1 (H200 timelines of wq at m=32 / m=128): the picks and their inline-record (RI) variants, plus the
# 396-CTA qkv m=32 cluster-11 layout (exactly 3 CTAs per SM) and the 216-CTA cluster-6 one against the 432-CTA cluster-12 pick
NAME = "wqtl1"
def wq(*t, ri=0): return ("wq",) + t + (0, 0, ri)
CANDS = {
    ("qkv_gate", 32): [wq(32, 1, 12, 2, 3, 2, 1, 1), wq(32, 1, 12, 2, 3, 2, 1, 1, ri=1), wq(32, 1, 11, 2, 3, 2, 1, 1), wq(32, 1, 3, 16, 12, 1, 4, 1),
                       wq(32, 1, 6, 4, 4, 2, 1, 1), wq(32, 1, 6, 4, 4, 2, 1, 1, ri=1)],   # cluster 6: 216 CTAs (H100: 124 SMs, best local)
    ("pooler", 32): [wq(32, 1, 2, 12, 12, 1, 4, 1), wq(32, 1, 2, 12, 12, 1, 4, 1, ri=1)],
    ("unpooler", 32): [wq(32, 1, 1, 16, 8, 1, 4, 1), wq(32, 1, 1, 16, 8, 1, 4, 1, ri=1)],
    ("qkv_gate", 128): [wq(128, 1, 3, 8, 8, 1, 4, 1)],
    ("pooler", 128): [wq(128, 1, 2, 12, 8, 1, 4, 1)],
}
