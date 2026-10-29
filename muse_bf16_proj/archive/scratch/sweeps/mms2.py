# sweep mms2 (local): consumer throughput of wq m=32 without W memory traffic (abl 8: the W ring completes at once,
# stale bytes) and also without x (abl 40), RS wgmma vs mma.sync (MMS)
NAME = "mms2"
def wq(cl, ws, xs, mms=0, abl=0, kq=4):
    return ("wq", 32, 1, cl, ws, xs, 1, kq, 1, 0, abl, 0, 0, 0, 0, mms)
CANDS = {
    ("pooler", 32): [wq(2, 12, 16), wq(2, 12, 16, 0, 8), wq(2, 12, 16, 1, 8), wq(2, 12, 16, 0, 40), wq(2, 12, 16, 1, 40),
                     wq(2, 12, 16, 1, 8, 2), wq(2, 12, 16, 0, 264), wq(2, 12, 16, 1, 264)],
    ("unpooler", 32): [wq(1, 12, 16), wq(1, 12, 16, 0, 8), wq(1, 12, 16, 1, 8), wq(1, 12, 16, 0, 40), wq(1, 12, 16, 1, 40)],
    ("qkv_gate", 32): [wq(3, 16, 12), wq(3, 16, 12, 0, 8), wq(3, 16, 12, 1, 8)],
}
