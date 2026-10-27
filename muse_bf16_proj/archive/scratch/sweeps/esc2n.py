# sweep esc2: does VE (rd code bit 23: escape correction by one mma after the loop, no escape code in the steps) recover
# the H200 cost of the 12-bit escape path? Each shape: 12-bit best, VE, and the escape-free diagnostic (bit 27, timed
# only, never selected: not lossless)
NAME = "esc2n"
V, N = 1 << 23, 1 << 27
def tri(t):
    return [t, t[:5] + (t[5] | N,)]
CANDS = {
    ("qkv_gate", 1): tri(("rd", 1, 1, 16, 1, 229)),
    ("qkv_gate", 8): tri(("rd", 1, 1, 16, 1, 229)),
    ("qkv_gate", 16): tri(("rd", 2, 1, 4, 4, 50275)),
    ("pooler", 1): tri(("rd", 1, 1, 16, 1, 229)),
    ("pooler", 8): tri(("rd", 1, 1, 16, 1, 229)),
    ("pooler", 16): tri(("rd", 2, 2, 8, 1, 49)),
    ("unpooler", 1): tri(("rd", 1, 2, 8, 4, 101)),
    ("unpooler", 8): tri(("rd", 1, 2, 8, 4, 101)),
    ("unpooler", 16): tri(("rd", 2, 2, 4, 1, 49)),
    ("o", 1): [("rd", 1, 2, 8, 1, 229), ],
    ("o", 8): [("rd", 1, 2, 8, 1, 229)],
    ("o", 16): [("rd", 2, 1, 4, 1, 1123)],
}
