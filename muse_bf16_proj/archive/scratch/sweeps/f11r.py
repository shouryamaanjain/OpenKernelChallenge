# sweep f11r: F11 escape-path cost on the H200 with the record blocks inline after unit 0 (F11R, code bit 29) vs the
# separate record read (F11), ablations F11A = 2 (wait + counts, no planes) / 3 (+ plane reads, no scatter) / 1 (no
# records at all; all three NOT lossless, diagnostic only), against the 12-bit picks. Pooler m=1/8/16, unpooler m=16.
NAME = "f11r"
F, R, V = 1 << 21, 1 << 29, 1 << 23
A1, A2, A3 = 1 << 22, 2 << 22, 3 << 22
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
CANDS = {
    ("pooler", 1): [rd(1, 1, 16, 1, V | 741), rd(1, 1, 16, 1, F | 229), rd(1, 1, 16, 1, F | R | 229), rd(1, 1, 16, 1, F | R | 37),
                    rd(1, 1, 16, 1, F | R | 229 | A2), rd(1, 1, 16, 1, F | R | 229 | A3), rd(1, 1, 16, 1, F | 229 | A1)],
    ("pooler", 8): [rd(1, 1, 16, 1, 2277), rd(1, 1, 16, 1, F | 229), rd(1, 1, 16, 1, F | R | 229), rd(1, 1, 16, 1, F | R | 37),
                    rd(1, 1, 16, 1, F | R | 229 | A3), rd(1, 1, 16, 1, F | 229 | A1)],
    ("pooler", 16): [rd(2, 2, 8, 1, V | 113), rd(2, 2, 8, 1, F | 113), rd(2, 1, 8, 1, F | R | 512 | 97), rd(2, 2, 8, 1, F | R | 97),
                     rd(2, 2, 8, 1, F | 113 | A1)],
    ("unpooler", 16): [rd(2, 2, 4, 1, V | 49), rd(2, 2, 4, 1, F | 49), rd(2, 2, 4, 1, F | 113), rd(2, 1, 4, 1, F | R | 512 | 97),
                       rd(2, 2, 4, 1, F | 49 | A1)],
}
