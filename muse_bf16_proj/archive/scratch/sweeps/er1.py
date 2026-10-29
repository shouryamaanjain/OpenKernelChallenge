# sweep er1: wq m=32 with early W slot release (ER, tuple field 13: the slot is freed right after the warp's LDS of its
# unit, not after the decode) so that big chunked copies (GS 2 / 3: 24 / 48 KB, like the best pure TMA stream) refill
# at once; vs the current picks. probe45: the W stream alone runs 1.5 us over a pure 48 KB x 2 stream.
NAME = "er1"
def wq(cl, ws, xs, gs=0, er=0, x9=0, x11=0):
    return ("wq", 32, 1, cl, ws, xs, 1, 4, 1, x9, 0, x11, gs, er)
CANDS = {
    ("pooler", 32): [wq(2, 12, 12), wq(2, 12, 20), wq(2, 12, 12, 0, 1), wq(2, 12, 20, 0, 1), wq(2, 8, 16, 1, 1), wq(2, 4, 12, 2, 1),
                     wq(2, 6, 12, 2, 1), wq(2, 2, 12, 3, 1), wq(2, 3, 12, 3, 1), wq(2, 4, 12, 2, 0)],
    ("unpooler", 32): [wq(1, 12, 12), wq(1, 16, 8, 0, 0, 1, 1), wq(1, 12, 12, 0, 1), wq(1, 4, 12, 2, 1), wq(1, 6, 12, 2, 1),
                       wq(1, 2, 12, 3, 1), wq(1, 3, 12, 3, 1)],
    ("qkv_gate", 32): [wq(3, 16, 12), wq(3, 16, 16), wq(3, 16, 12, 0, 1), wq(3, 16, 16, 0, 1)],
}
