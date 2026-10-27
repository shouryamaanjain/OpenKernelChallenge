# local, under the GPU lock: VE vs VE + RS (TMA records) vs no escapes, qkv m=1 (CP2) and pooler m=1 (NE)
NAME = "tl10"
V, RS, XF = 1 << 23, 1 << 31, 1 << 32
NOESC = 1 << 27
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 117 | V), ("rd", 1, 1, 16, 1, 117 | V | RS), ("rd", 1, 1, 16, 1, 117 | NOESC),
                      ("rd", 1, 1, 16, 1, 741 | V), ("rd", 1, 1, 16, 1, 741 | V | RS)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 741 | V), ("rd", 1, 1, 16, 1, 741 | V | RS), ("rd", 1, 1, 16, 1, 741 | NOESC)],
}
