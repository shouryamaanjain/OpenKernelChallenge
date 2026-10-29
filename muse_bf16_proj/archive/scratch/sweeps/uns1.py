# sweep uns1 (local): wq m=32 consumer-only (abl 8) and full after unsigned ring arithmetic; WS 12 vs 16 (power of 2)
NAME = "uns1"
def wq(ws, xs, abl=0, cl=2):
    return ("wq", 32, 1, cl, ws, xs, 1, 4, 1, 0, abl, 0, 0, 0, 0)
CANDS = {("pooler", 32): [wq(12, 16), wq(16, 16), wq(12, 16, 8), wq(16, 16, 8), wq(8, 16, 8), wq(16, 16, 264)],
         ("unpooler", 32): [wq(12, 16, 0, 1), wq(16, 16, 0, 1)]}
