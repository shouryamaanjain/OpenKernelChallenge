# probe wqw2: per-CTA end-time spread of wq m=32 on the H200 (WQ_WATCH): 6 KB x 12 (pick) vs 24 / 48 KB chunks with
# early release, W-only diagnostics (abl 37), which CTAs straggle and whether they repeat across runs
NAME = "wqw2"
def wq(cl, ws, xs, gs=0, er=0, abl=0):
    return ("wq", 32, 1, cl, ws, xs, 1, 4, 1, 0, abl, 0, gs, er)
CANDS = {
    ("pooler", 32): [wq(2, 12, 12), wq(2, 4, 12, 2, 1), wq(2, 6, 12, 2, 1), wq(2, 2, 12, 3, 1), wq(2, 12, 12, 0, 0, 37), wq(2, 4, 12, 2, 1, 37)],
    ("unpooler", 32): [wq(1, 12, 12), wq(1, 4, 12, 2, 1), wq(1, 3, 12, 3, 1), wq(1, 4, 12, 2, 1, 37)],
}
