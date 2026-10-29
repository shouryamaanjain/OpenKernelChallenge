# sweep rdab: H200 breakdown of the rd picks (diagnostic ablations, code bits 24-27: 1 << 24 no mma, 25 no decode,
# 26 no x loads, 27 no escape patching; all four = rd's bare load pattern). Tuner us ~ t + 5.1; pure TMA stream t
# (probe47): 50.3 MB 11.2-11.3, 28.3 MB 6.6-6.7, 12.6 MB 3.26.
NAME = "rdab"
V = 1 << 23
A_MMA, A_DEC, A_X, A_ESC = 1 << 24, 1 << 25, 1 << 26, 1 << 27
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
def six(mt, st, wk, cs, code):
    return [rd(mt, st, wk, cs, code), rd(mt, st, wk, cs, code | A_ESC), rd(mt, st, wk, cs, code | A_ESC | A_MMA),
            rd(mt, st, wk, cs, code | A_ESC | A_MMA | A_DEC), rd(mt, st, wk, cs, code | A_ESC | A_X),
            rd(mt, st, wk, cs, code | A_ESC | A_MMA | A_DEC | A_X)]
CANDS = {
    ("pooler", 1): six(1, 1, 16, 1, V | 741),
    ("qkv_gate", 1): six(1, 1, 16, 1, V | 613),
    ("o", 1): six(1, 2, 8, 1, V | 101),
    ("pooler", 16): six(2, 2, 8, 1, V | 113),
    ("qkv_gate", 8): six(1, 1, 16, 1, V | 741),
    ("unpooler", 16): six(2, 2, 4, 1, V | 49),
}
