# sweep wqc2 (local): consumer-only (abl 8: no W memory) time of the wqc1 consumer-chain variants, wq m=32
NAME = "wqc2"
def wq(cl, ws, xs, dp=1, abl=8):
    return ("wq", 32, 1, cl, ws, xs, dp, 4, 1, 0, abl, 0, 0, 0, 0)
CANDS = {
    ("pooler", 32): [wq(2, 12, 16), wq(2, 12, 16, 2), wq(2, 12, 16, 3), wq(2, 12, 16, 321), wq(2, 4, 8, 641), wq(2, 4, 8, 961),
                     wq(2, 4, 16, 21), wq(2, 12, 16, 1, 0)],
    ("unpooler", 32): [wq(1, 12, 16), wq(1, 12, 16, 3), wq(1, 12, 16, 321), wq(1, 4, 8, 641), wq(1, 4, 16, 21)],
}
