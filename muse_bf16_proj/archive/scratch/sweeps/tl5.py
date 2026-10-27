# local: VE pass duration (TL3 stamp before the pass vs loop end after it)
NAME = "tl5"
V, P = 1 << 23, 1 << 22
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 117 | V), ("rd", 1, 1, 16, 1, 229 | V), ("rd", 1, 1, 16, 1, 741 | V)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 741 | V)],
    ("o", 1): [("rd", 1, 2, 8, 1, 229 | V | P), ("rd", 1, 2, 8, 1, 229 | V)],
}
