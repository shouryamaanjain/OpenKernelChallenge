# sweep mms3 (local): consumer-only (abl 8) breakdown of wq pooler m=32: + no wgmma (1), + no decode (4), + no x (32)
NAME = "mms3"
def wq(abl):
    return ("wq", 32, 1, 2, 12, 16, 1, 4, 1, 0, abl, 0, 0, 0, 0, 0)
CANDS = {("pooler", 32): [wq(0), wq(8), wq(9), wq(12), wq(13), wq(40), wq(41), wq(45), wq(8 | 256), wq(9 | 4 | 32 | 256)]}
