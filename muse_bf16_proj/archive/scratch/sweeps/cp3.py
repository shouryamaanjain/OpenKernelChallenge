# sweep cp3: in-flight depth via rd's per-warp cp.async smem rings at m = 1 / 8 (never used there: all picks CP = 0 with
# next-early = 2 units in flight per warp, ~96 KB per SM). CP = 2 / 3 keeps 2-3 units per warp in shared memory (no
# registers: the 64-register occupancy cap and qkv's 144-CTA layout stay), so the per-warp latency chains get shorter.
NAME = "cp3"
V = 1 << 23
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
def cps(mt, st, wk, cs, base, ne_code):
    return [rd(mt, st, wk, cs, ne_code)] + [rd(mt, st, wk, cs, base | (cp << 3)) for cp in (1, 2, 3)]
CANDS = {
    ("pooler", 1): cps(1, 1, 16, 1, V | 229, V | 741),
    ("pooler", 8): cps(1, 1, 16, 1, 2277 & ~512, 2277) + [rd(1, 1, 16, 1, V | 229 | 24)],
    ("qkv_gate", 1): cps(1, 1, 16, 1, V | 101, V | 613),
    ("qkv_gate", 8): cps(1, 1, 16, 1, V | 229, V | 741),
    ("o", 1): [rd(1, 2, 8, 1, V | 101), rd(1, 1, 8, 1, V | 101 | 16), rd(1, 1, 8, 1, V | 101 | 24)],
}
