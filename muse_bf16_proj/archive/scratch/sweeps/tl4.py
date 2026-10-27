# local (H100) check: does issuing the VE record load late (code bit 7) remove the first-unit delay of CP2 117|V?
NAME = "tl4"
V, P = 1 << 23, 1 << 22
NOESC = 1 << 27
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 117 | V), ("rd", 1, 1, 16, 1, 245 | V), ("rd", 1, 1, 16, 1, 117 | NOESC),
                      ("rd", 1, 1, 16, 1, 229 | V), ("rd", 1, 1, 16, 1, 741 | V)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 741 | V), ("rd", 1, 1, 16, 1, 741 | NOESC), ("rd", 1, 1, 16, 1, 229 | V)],
}
