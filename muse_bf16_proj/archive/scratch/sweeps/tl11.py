# timeline probe tl11 (H200): where do the m=16 rd picks lose their ~2 us over the stream floor? v87 picks with probe
# ablations (24 no mma, 25 no decode, 26 no x, 27 no escapes) and RS (31: records by TMA, read after the loop)
NAME = "tl11"
V, RS = 1 << 23, 1 << 31
NOMMA, NODEC, NOX, NOESC = 1 << 24, 1 << 25, 1 << 26, 1 << 27
ALL = NOMMA | NODEC | NOX
def five(mt, st, wk, cs, code):
    return [("rd", mt, st, wk, cs, code | V), ("rd", mt, st, wk, cs, code | V | RS), ("rd", mt, st, wk, cs, code | NOESC),
            ("rd", mt, st, wk, cs, code | V | NOX), ("rd", mt, st, wk, cs, code | V | ALL)]
CANDS = {
    ("qkv_gate", 16): five(2, 1, 4, 4, 50275),
    ("pooler", 16): five(2, 2, 8, 1, 113),
    ("o", 16): five(2, 1, 4, 1, 1123),
    ("unpooler", 16): five(2, 2, 4, 1, 49),
}
