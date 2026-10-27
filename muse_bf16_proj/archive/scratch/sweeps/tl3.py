# timeline probe tl3: what chains rd's units on the H200? v87 picks for the m=1/8 shapes with probe ablations
# (code bits 24 no mma, 25 no decode, 26 no x loads (constant B), 27 no escape handling)
NAME = "tl3"
V, P = 1 << 23, 1 << 22
NOMMA, NODEC, NOX, NOESC = 1 << 24, 1 << 25, 1 << 26, 1 << 27
ALL = NOMMA | NODEC | NOX
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 117 | V), ("rd", 1, 1, 16, 1, 117 | V | NOX), ("rd", 1, 1, 16, 1, 117 | V | ALL),
                      ("rd", 1, 1, 16, 1, 117 | NOESC), ("rd", 1, 1, 16, 1, 117 | V | NOMMA | NODEC)],
    ("qkv_gate", 8): [("rd", 1, 1, 16, 1, 741 | V), ("rd", 1, 1, 16, 1, 741 | V | NOX), ("rd", 1, 1, 16, 1, 741 | V | ALL)],
    ("pooler", 1): [("rd", 1, 1, 16, 1, 741 | V), ("rd", 1, 1, 16, 1, 741 | V | NOX), ("rd", 1, 1, 16, 1, 741 | V | ALL),
                    ("rd", 1, 1, 16, 1, 741 | NOESC)],
    ("o", 1): [("rd", 1, 2, 8, 1, 229 | V | P), ("rd", 1, 2, 8, 1, 229 | V | P | NOX), ("rd", 1, 2, 8, 1, 229 | V | P | ALL)],
}
