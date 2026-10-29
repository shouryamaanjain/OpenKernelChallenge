# probe wqw1: wq m=32 W / x stream timelines on the H200 (WQ_WATCH): picks, a W-only diagnostic (abl 1 | 4 | 32: no
# wgmma, fake decode, no x), 48 KB x 2-3 chunks (GS 3, ER), qkv CL=3.
NAME = "wqw1"
def wq(cl, ws, xs, gs=0, er=0, abl=0):
    return ("wq", 32, 1, cl, ws, xs, 1, 4, 1, 0, abl, 0, gs, er)
CANDS = {
    ("pooler", 32): [wq(2, 12, 12), wq(2, 12, 20), wq(2, 12, 12, 0, 0, 37), wq(2, 2, 12, 3, 1), wq(2, 4, 12, 2, 1)],
    ("unpooler", 32): [wq(1, 12, 12), wq(1, 12, 12, 0, 0, 37), wq(1, 3, 12, 3, 1)],
    ("qkv_gate", 32): [wq(3, 16, 12), wq(3, 16, 12, 0, 0, 37)],
}
