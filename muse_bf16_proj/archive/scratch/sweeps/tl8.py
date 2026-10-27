# local: XF (x before the CP prologue, code bit 32) and RS (records via smem, bit 31) for the CP2 qkv m=1 pick
NAME = "tl8"
V, RS, XF = 1 << 23, 1 << 31, 1 << 32
NOESC = 1 << 27
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 117 | V), ("rd", 1, 1, 16, 1, 117 | V | XF), ("rd", 1, 1, 16, 1, 117 | V | XF | RS),
                      ("rd", 1, 1, 16, 1, 117 | NOESC), ("rd", 1, 1, 16, 1, 117 | V | RS)],
}
