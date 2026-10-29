# sweep wr2: the o m=16 winner's layout (WR = 4 strips per CTA, ST = 4: every unit of a warp in flight at t = 0, one CTA
# per SM) for o m=32 (MT = 4) and o m=8 / 1, plus qkv m=16 K-split variants (CS 2 / 4) without the occupancy cap.
NAME = "wr2"
V, W2, W4 = 1 << 23, 2048, 4096
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
CANDS = {
    ("o", 32): [("ol", 32), rd(4, 1, 4, 1, V | 3171), rd(4, 4, 4, 1, V | W4 | 97), rd(4, 2, 4, 1, V | W4 | 97), rd(4, 4, 4, 1, V | W2 | 97),
                rd(4, 2, 4, 1, V | W2 | 97)],
    ("o", 16): [rd(2, 4, 4, 1, V | W4 | 97), rd(2, 4, 4, 1, V | W2 | 97), rd(2, 4, 4, 1, V | W4 | 1123), rd(2, 4, 2, 1, V | W4 | 97)],
    ("o", 8): [rd(1, 2, 8, 1, V | 101), rd(1, 4, 4, 1, V | W4 | 97), rd(1, 2, 8, 1, V | W2 | 97)],
    ("qkv_gate", 16): [rd(2, 1, 4, 4, V | 50275), rd(2, 2, 4, 4, V | 97), rd(2, 4, 4, 4, V | 97), rd(2, 2, 8, 2, V | 97), rd(2, 4, 8, 2, V | 97)],
}
