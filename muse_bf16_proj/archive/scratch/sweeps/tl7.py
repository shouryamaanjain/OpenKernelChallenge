# local: VE records via cp.async into shared memory (RS, code bit 31) vs register record loads
NAME = "tl7"
V, P, RS = 1 << 23, 1 << 22, 1 << 31
NOESC = 1 << 27
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 117 | V), ("rd", 1, 1, 16, 1, 117 | V | RS), ("rd", 1, 1, 16, 1, 117 | NOESC),
                      ("rd", 1, 1, 16, 1, 741 | V | RS)],
    ("qkv_gate", 8): [("rd", 1, 1, 16, 1, 741 | V), ("rd", 1, 1, 16, 1, 741 | V | RS)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 741 | V), ("rd", 1, 1, 16, 1, 741 | V | RS), ("rd", 1, 1, 16, 1, 741 | NOESC)],
    ("o", 1): [("rd", 1, 2, 8, 1, 229 | V | P), ("rd", 1, 2, 8, 1, 229 | V | RS)],
}
