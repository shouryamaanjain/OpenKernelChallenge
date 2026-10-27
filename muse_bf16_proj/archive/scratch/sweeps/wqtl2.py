# local (H100) exploration: qkv m=32 wq layouts vs the cluster-12 pick (432 CTAs on 116 SMs): 128-row CTAs (NWG = 2)
# with cluster 6 / 4 / 3, 64-row CTAs with cluster 6 / 4
NAME = "wqtl2"
def wq(*t, ri=0): return ("wq",) + t + (0, 0, ri)
CANDS = {
    ("qkv_gate", 32): [wq(32, 1, 12, 2, 3, 2, 1, 1), wq(32, 2, 6, 4, 4, 1, 1, 1), wq(32, 2, 6, 6, 12, 1, 2, 1), wq(32, 2, 6, 8, 8, 1, 1, 1),
                       wq(32, 2, 4, 6, 12, 1, 2, 1), wq(32, 2, 3, 8, 8, 1, 1, 1), wq(32, 1, 6, 4, 4, 2, 1, 1), wq(32, 1, 4, 8, 8, 1, 4, 1)],
}
