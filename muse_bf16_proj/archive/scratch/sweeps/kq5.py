# sweep kq5 (local): wq m=32 with 5 / 6 K-phase warpgroups (more chains in flight per SM; rings multiple of KQ;
# K-phase reduction needs XS >= 9 at KQ 5). consumer-only (abl 8) + full
NAME = "kq5"
def wq(cl, ws, xs, kq=4, abl=0):
    return ("wq", 32, 1, cl, ws, xs, 1, kq, 1, 0, abl, 0, 0, 0, 0)
CANDS = {
    ("pooler", 32): [wq(2, 12, 16), wq(2, 10, 10, 5), wq(2, 15, 10, 5), wq(2, 12, 12, 6), wq(2, 12, 16, 4, 8), wq(2, 10, 10, 5, 8),
                     wq(2, 15, 10, 5, 8), wq(2, 12, 12, 6, 8)],
    ("unpooler", 32): [wq(1, 12, 16), wq(1, 10, 10, 5), wq(1, 12, 12, 6)],
}
