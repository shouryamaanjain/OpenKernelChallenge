# sweep rs1 (H200): VE records by a per-warp TMA bulk copy into shared memory, read only after the loop (rd code bit
# 31, RS) vs the register record load, for every small-m rd VE pick of v87/v88. tl3 (H200): qkv m=1 CP2 VE starts its
# first unit 0.6 us late and ends 0.9 us later than with no escape handling; RS removes the start delay on the H100.
NAME = "rs1"
V, RS = 1 << 23, 1 << 31
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
def pair(mt, st, wk, cs, code): return [rd(mt, st, wk, cs, code | V), rd(mt, st, wk, cs, code | V | RS)]
CANDS = {
    ("qkv_gate", 1): pair(1, 1, 16, 1, 117) + pair(1, 1, 16, 1, 741) + pair(1, 1, 16, 1, 229),
    ("qkv_gate", 8): pair(1, 1, 16, 1, 741) + pair(1, 1, 16, 1, 229),
    ("qkv_gate", 16): pair(2, 1, 4, 4, 50275),
    ("pooler", 1): pair(1, 1, 16, 1, 741) + pair(1, 1, 16, 1, 229),
    ("pooler", 8): pair(1, 1, 16, 1, 229) + [rd(1, 1, 16, 1, 37)],
    ("pooler", 16): pair(2, 2, 8, 1, 113) + pair(2, 2, 8, 1, 49),
    ("o", 1): pair(1, 2, 8, 1, 229) + [rd(1, 2, 8, 1, 229 | V | (1 << 22))],
    ("o", 8): pair(1, 2, 8, 1, 229) + [rd(1, 2, 8, 1, 229 | V | (1 << 22))],
    ("o", 16): pair(2, 1, 4, 1, 1123),
    ("unpooler", 8): pair(1, 2, 8, 4, 101),
    ("unpooler", 16): pair(2, 2, 4, 1, 49),
}
