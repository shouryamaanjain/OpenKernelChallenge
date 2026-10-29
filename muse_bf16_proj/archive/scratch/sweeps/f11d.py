# sweep f11d: F11 with deferred escape correction (F11D, rd code bits 21 + 28: escapes decode to the window bottom,
# every lane adds x w - x v for its fragment rows' escapes after the first ST group, x gathered from global / L1) on the
# H200 vs the 12-bit picks and F11 without records (diagnostic); plus x L2 prefetch (XPF, code bit 20) for rd.
NAME = "f11d"
F, D, V, XP = 1 << 21, 1 << 28, 1 << 23, 1 << 20
A1 = 1 << 22
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
CANDS = {
    ("pooler", 1): [rd(1, 1, 16, 1, V | 741), rd(1, 1, 16, 1, F | 229 | A1), rd(1, 1, 16, 1, F | D | 229), rd(1, 1, 16, 1, F | D | 37),
                    rd(1, 1, 16, 1, F | D | 101), rd(1, 1, 16, 1, V | 741 | XP)],
    ("pooler", 8): [rd(1, 1, 16, 1, 2277), rd(1, 1, 16, 1, F | 229 | A1), rd(1, 1, 16, 1, F | D | 229), rd(1, 1, 16, 1, 2277 | XP)],
    ("qkv_gate", 1): [rd(1, 1, 16, 1, V | 613), rd(1, 1, 16, 1, V | 613 | XP), rd(1, 1, 16, 1, F | D | 229)],
    ("o", 1): [rd(1, 2, 8, 1, V | 101), rd(1, 2, 8, 1, V | 101 | XP), rd(1, 1, 8, 1, F | D | 613)],
    ("pooler", 16): [rd(2, 2, 8, 1, V | 113), rd(2, 2, 8, 1, V | 113 | XP), rd(2, 2, 8, 1, F | D | 113)],
}
