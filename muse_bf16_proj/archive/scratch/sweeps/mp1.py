# sweep mp1 (production build, no WATCH): wq m=32 with 4 issuing producer lanes (MP, tuple field 14) for W and x - the
# probe-build timelines show the consumers / producers throttling a W stream that alone ends ~2.4 us earlier - plus MP
# with 24 KB chunks + early release, and no-escape-patching diagnostics (abl 256) for the per-CTA spread
NAME = "mp1"
def wq(cl, ws, xs, gs=0, er=0, mp=0, abl=0):
    return ("wq", 32, 1, cl, ws, xs, 1, 4, 1, 0, abl, 0, gs, er, mp)
CANDS = {
    ("pooler", 32): [wq(2, 12, 12), wq(2, 12, 12, 0, 0, 1), wq(2, 12, 20, 0, 0, 1), wq(2, 16, 16, 0, 0, 1), wq(2, 4, 12, 2, 1, 1),
                     wq(2, 12, 12, 0, 0, 0, 256)],
    ("unpooler", 32): [wq(1, 12, 12), wq(1, 12, 12, 0, 0, 1), wq(1, 16, 16, 0, 0, 1), wq(1, 4, 12, 2, 1, 1), wq(1, 12, 12, 0, 0, 0, 256)],
    ("qkv_gate", 32): [wq(3, 16, 12), wq(3, 16, 12, 0, 0, 1), wq(3, 16, 16, 0, 0, 1), wq(3, 16, 12, 0, 0, 0, 256)],
}
