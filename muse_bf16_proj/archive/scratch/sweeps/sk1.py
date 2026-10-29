# sweep sk1 (local): is wq's m=32 handshake skeleton the single producer thread? consumer-only (abl 8) and bare
# skeleton (abl 301) with 1 vs 4 issuing producer lanes (MP); abl 309 = skeleton without the W producer at all
NAME = "sk1"
def wq(abl, mp=0, ws=12, xs=16):
    return ("wq", 32, 1, 2, ws, xs, 1, 4, 1, 0, abl, 0, 0, 0, mp)
CANDS = {("pooler", 32): [wq(0), wq(8), wq(8, 1), wq(301), wq(301, 1), wq(309), wq(8, 0, 4, 16), wq(8, 0, 24, 16)]}
