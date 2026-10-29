# sweep f11h: (a) the H200 potential of an 11-bit format: F11 units with escape handling off (rd code bit 22, F11A = 1:
# no record block, escapes left at the window bottom; NOT lossless, diagnostic only) vs F11 with its xor planes and the
# 12-bit picks with / without escape patching (code bit 27, diagnostic); (b) wq m=32 ring depth: deeper x rings and
# chunked W (GS) with more W in flight.
NAME = "f11h"
F, NR, N27, V = 1 << 21, 1 << 22, 1 << 27, 1 << 23
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
def wq(cl, ws, xs, gs=0, x9=0, x11=0):
    return ("wq", 32, 1, cl, ws, xs, 1, 4, 1, x9, 0, x11, gs) if gs or x9 or x11 else ("wq", 32, 1, cl, ws, xs, 1, 4, 1)
CANDS = {
    ("pooler", 1): [rd(1, 1, 16, 1, V | 741), rd(1, 1, 16, 1, (V | 741) | N27), rd(1, 1, 16, 1, F | 229), rd(1, 1, 16, 1, F | 229 | NR),
                    rd(1, 1, 16, 1, F | 37 | NR)],
    ("pooler", 8): [rd(1, 1, 16, 1, 2277), rd(1, 1, 16, 1, 2277 | N27), rd(1, 1, 16, 1, F | 229), rd(1, 1, 16, 1, F | 229 | NR)],
    ("qkv_gate", 1): [rd(1, 1, 16, 1, V | 613), rd(1, 1, 16, 1, (V | 613) | N27), rd(1, 1, 16, 1, F | 229), rd(1, 1, 16, 1, F | 229 | NR)],
    ("qkv_gate", 8): [rd(1, 1, 16, 1, V | 741), rd(1, 1, 16, 1, (V | 741) | N27), rd(1, 1, 16, 1, F | 229), rd(1, 1, 16, 1, F | 229 | NR)],
    ("o", 1): [rd(1, 2, 8, 1, V | 101), rd(1, 2, 8, 1, (V | 101) | N27), rd(1, 1, 8, 1, F | 613), rd(1, 1, 8, 1, F | 613 | NR)],
    ("o", 8): [rd(1, 2, 8, 1, V | 101), rd(1, 2, 8, 1, (V | 101) | N27), rd(1, 1, 8, 1, F | 613), rd(1, 1, 8, 1, F | 613 | NR)],
    ("pooler", 16): [rd(2, 2, 8, 1, V | 113), rd(2, 2, 8, 1, (V | 113) | N27), rd(2, 2, 8, 1, F | 113), rd(2, 2, 8, 1, F | 113 | NR),
                     rd(2, 2, 8, 1, F | 49 | NR)],
    ("pooler", 32): [wq(2, 12, 12), wq(2, 12, 16), wq(2, 12, 20), wq(2, 16, 16), wq(2, 8, 16), wq(2, 6, 12, 1), wq(2, 8, 16, 1),
                     wq(2, 4, 12, 2), wq(2, 6, 12, 2)],
    ("unpooler", 32): [wq(1, 16, 8, 0, 1, 1), wq(1, 3, 8, 2), wq(1, 12, 12), wq(1, 12, 16), wq(1, 16, 12), wq(1, 6, 12, 1),
                       wq(1, 4, 12, 2), wq(1, 6, 12, 2)],
    ("qkv_gate", 32): [wq(3, 16, 12), wq(3, 16, 16), wq(3, 12, 16), wq(3, 12, 20), wq(3, 8, 16)],
}
