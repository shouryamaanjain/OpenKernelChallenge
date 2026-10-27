# timeline probe tl1: small-m rd kernels on the H200 (per-CTA globaltimer stamps): v82 picks + cp1 winners
NAME = "tl1"
V = 1 << 23
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 229 | V), ("rd", 1, 1, 16, 1, 117 | V), ("rd", 1, 1, 16, 1, 741 | V)],
    ("qkv_gate", 8): [("rd", 1, 1, 16, 1, 229 | V), ("rd", 1, 1, 16, 1, 741 | V)],
    ("qkv_gate", 16): [("rd", 2, 1, 4, 4, 50275 | V)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 229 | V), ("rd", 1, 1, 16, 1, 117 | V)],
    ("pooler", 16): [("rd", 2, 2, 8, 1, 113 | V)],
    ("o", 1): [("rd", 1, 2, 8, 1, 229 | V)],
    ("o", 16): [("rd", 2, 1, 4, 1, 1123 | V)],
    ("unpooler", 16): [("rd", 2, 2, 4, 1, 49 | V)],
}
