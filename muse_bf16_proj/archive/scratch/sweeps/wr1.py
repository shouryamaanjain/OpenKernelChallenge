# sweep wr1: deep per-warp pipelines at one CTA per SM. Several strips per CTA (WR = 2 / 4, code bits 11-12) bring
# qkv to 72 CTAs, pooler / o / unpooler m=16 to 128 CTAs, so the 64-register occupancy cap (2 CTAs per SM) goes away
# and ST = 2 / 4 units can be in flight per warp (96 KB per SM at ST 4, like the best pure stream).
NAME = "wr1"
V, W2, W4 = 1 << 23, 2048, 4096
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
CANDS = {
    ("qkv_gate", 1): [rd(1, 1, 16, 1, V | 613), rd(1, 2, 8, 1, V | W2 | 97), rd(1, 4, 8, 1, V | W2 | 97), rd(1, 4, 8, 1, V | W2 | 1123),
                      rd(1, 2, 16, 1, V | W2 | 97)],
    ("qkv_gate", 8): [rd(1, 1, 16, 1, V | 741), rd(1, 2, 8, 1, V | W2 | 97), rd(1, 4, 8, 1, V | W2 | 97), rd(1, 4, 8, 1, V | W2 | 1123)],
    ("pooler", 1): [rd(1, 1, 16, 1, V | 741), rd(1, 2, 8, 1, V | W2 | 97), rd(1, 4, 8, 1, V | W2 | 97), rd(1, 4, 8, 1, V | W2 | 1123)],
    ("pooler", 8): [rd(1, 1, 16, 1, 2277), rd(1, 2, 8, 1, V | W2 | 97), rd(1, 4, 8, 1, V | W2 | 97), rd(1, 4, 8, 1, V | W2 | 1123)],
    ("o", 1): [rd(1, 2, 8, 1, V | 101), rd(1, 4, 4, 1, V | W4 | 97), rd(1, 2, 4, 1, V | W4 | 97), rd(1, 4, 4, 1, V | W4 | 1123)],
    ("o", 16): [rd(2, 1, 4, 1, V | 1123), rd(2, 4, 4, 1, V | W4 | 97), rd(2, 2, 4, 1, V | W4 | 97), rd(2, 4, 4, 1, V | W4 | 1123)],
    ("unpooler", 16): [rd(2, 2, 4, 1, V | 49), rd(2, 4, 4, 1, V | W4 | 97), rd(2, 2, 4, 1, V | W4 | 97)],
    ("pooler", 16): [rd(2, 2, 8, 1, V | 113), rd(2, 4, 8, 1, V | W2 | 97), rd(2, 2, 8, 1, V | W2 | 97)],
}
