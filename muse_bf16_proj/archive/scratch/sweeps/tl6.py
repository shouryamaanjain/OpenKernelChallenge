# local: does the (unconsumed-in-loop) VE record load itself cause the tail spread? NOESC built with RD_PROBE_LATEWAIT
NAME = "tl6"
V = 1 << 23
NOESC = 1 << 27
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 117 | V), ("rd", 1, 1, 16, 1, 117 | NOESC), ("rd", 1, 1, 16, 1, 245 | NOESC)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 741 | V), ("rd", 1, 1, 16, 1, 741 | NOESC)],
}
