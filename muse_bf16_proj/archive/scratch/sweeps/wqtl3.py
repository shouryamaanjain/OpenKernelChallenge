# local check: wq m=32 pooler / unpooler with 2 k-blocks per W slot (UB = 2: 12 KB bulk copies at NWG = 1) vs the picks
NAME = "wqtl3"
def wq(*t, ri=0): return ("wq",) + t + (0, 0, ri)
CANDS = {
    ("pooler", 32): [wq(32, 1, 2, 12, 12, 1, 4, 1), wq(32, 1, 2, 12, 12, 11, 2, 1), wq(32, 1, 2, 8, 12, 11, 1, 1), wq(32, 1, 2, 6, 12, 11, 2, 1)],
    ("unpooler", 32): [wq(32, 1, 1, 16, 8, 1, 4, 1), wq(32, 1, 1, 16, 8, 11, 2, 1), wq(32, 1, 1, 8, 8, 11, 1, 1), wq(32, 1, 1, 8, 8, 11, 2, 1)],
}
