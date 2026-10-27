# sweep esc: H200 cost of the 12-bit escape path in rd: every config with and without escape patching (code bit 27,
# diagnostic only: timed, never selected by the probe's tuner)
NAME = "esc"
N = 1 << 27
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 229), ("rd", 1, 1, 16, 1, 229 | N), ("rd", 1, 1, 16, 1, 101), ("rd", 1, 1, 16, 1, 101 | N)],
    ("o", 1): [("rd", 1, 2, 8, 1, 101), ("rd", 1, 2, 8, 1, 101 | N), ("rd", 1, 2, 8, 1, 2149), ("rd", 1, 2, 8, 1, 2149 | N)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 229), ("rd", 1, 1, 16, 1, 229 | N), ("rd", 1, 1, 16, 1, 37), ("rd", 1, 1, 16, 1, 37 | N)],
    ("unpooler", 1): [("rd", 1, 2, 8, 4, 101), ("rd", 1, 2, 8, 4, 101 | N)],
    ("o", 8): [("rd", 1, 2, 8, 1, 101), ("rd", 1, 2, 8, 1, 101 | N)],
    ("unpooler", 8): [("rd", 1, 2, 8, 4, 101), ("rd", 1, 2, 8, 4, 101 | N)],
    ("qkv_gate", 16): [("rd", 2, 1, 4, 4, 50275), ("rd", 2, 1, 4, 4, 50275 | N)],
    ("o", 16): [("rd", 2, 1, 4, 1, 1123), ("rd", 2, 1, 4, 1, 1123 | N)],
    ("pooler", 16): [("rd", 2, 2, 8, 1, 49), ("rd", 2, 2, 8, 1, 49 | N)],
    ("unpooler", 16): [("rd", 2, 2, 4, 1, 49), ("rd", 2, 2, 4, 1, 49 | N)],
}
