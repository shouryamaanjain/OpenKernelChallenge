# sweep mms1: wq m=32 with mma.sync consumers (MMS, tuple field 15) vs the RS wgmma (H200 wqw3: the wgmma groups throttle
# the W ring; no-wgmma ablation ends 2.4 us earlier)
NAME = "mms1"
def wq(cl, ws, xs, mms=0, er=0, gs=0, kq=4, nt=32):
    return ("wq", nt, 1, cl, ws, xs, 1, kq, 1, 0, 0, 0, gs, er, 0, mms)
CANDS = {
    ("pooler", 32): [wq(2, 12, 16), wq(2, 12, 16, 1), wq(2, 12, 12, 1), wq(2, 12, 16, 1, 1), wq(2, 4, 12, 1, 1, 2), wq(2, 12, 16, 1, 0, 0, 2)],
    ("unpooler", 32): [wq(1, 12, 16), wq(1, 12, 16, 1), wq(1, 12, 12, 1), wq(1, 12, 16, 1, 1), wq(1, 4, 12, 1, 1, 2)],
    ("qkv_gate", 32): [wq(3, 16, 12), wq(3, 16, 12, 1), wq(3, 16, 16, 1), wq(3, 16, 12, 1, 1)],
    ("o", 32): [("ol", 32), wq(1, 16, 16), wq(1, 16, 16, 1)],
}
