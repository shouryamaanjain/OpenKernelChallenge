# sweep vep1: VE vs VEP (code bit 22 with VE: the VE correction's x values gathered before the main loop instead of
# by dependent loads after it; H200 timelines put the post-loop VE pass at ~0.25 us for o m=1)
NAME = "vep1"
V, P = 1 << 23, 1 << 22
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
CANDS = {
    ("qkv_gate", 1): [rd(1, 1, 16, 1, 229 | V), rd(1, 1, 16, 1, 229 | V | P), rd(1, 1, 16, 1, 741 | V), rd(1, 1, 16, 1, 741 | V | P)],
    ("qkv_gate", 8): [rd(1, 1, 16, 1, 229 | V), rd(1, 1, 16, 1, 741 | V | P), rd(1, 1, 16, 1, 229 | V | P)],
    ("qkv_gate", 16): [rd(2, 1, 4, 4, 50275 | V), rd(2, 1, 4, 4, 50275 | V | P)],
    ("pooler", 1): [rd(1, 1, 16, 1, 229 | V), rd(1, 1, 16, 1, 229 | V | P)],
    ("pooler", 8): [rd(1, 1, 16, 1, 37), rd(1, 1, 16, 1, 229 | V | P), rd(1, 1, 16, 1, 37 | V | P)],
    ("pooler", 16): [rd(2, 2, 8, 1, 113 | V), rd(2, 2, 8, 1, 113 | V | P)],
    ("o", 1): [rd(1, 2, 8, 1, 229 | V), rd(1, 2, 8, 1, 229 | V | P)],
    ("o", 8): [rd(1, 2, 8, 1, 229 | V), rd(1, 2, 8, 1, 229 | V | P)],
    ("o", 16): [rd(2, 1, 4, 1, 1123 | V), rd(2, 1, 4, 1, 1123 | V | P)],
    ("unpooler", 8): [("r8", 16, 1), rd(1, 2, 8, 4, 101 | V), rd(1, 2, 8, 4, 101 | V | P)],
    ("unpooler", 16): [rd(2, 2, 4, 1, 49 | V), rd(2, 2, 4, 1, 49 | V | P)],
}
