# sweep vei1: VE records inline after unit 0 (VEI, rd code bit 33) and the step-1 x gather (VEG, bit 34) vs register
# records (VE) and TMA records (RS, bit 31)
NAME = "vei1"
V, RS, VEI, VEG = 1 << 23, 1 << 31, 1 << 33, 1 << 34
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
def four(mt, st, wk, cs, code):
    return [rd(mt, st, wk, cs, code | V), rd(mt, st, wk, cs, code | V | RS), rd(mt, st, wk, cs, code | V | VEI),
            rd(mt, st, wk, cs, code | V | VEI | VEG)]
CANDS = {
    ("qkv_gate", 1): four(1, 1, 16, 1, 117) + four(1, 1, 16, 1, 741),
    ("qkv_gate", 8): four(1, 1, 16, 1, 741),
    ("qkv_gate", 16): four(2, 1, 4, 4, 50275),
    ("pooler", 1): four(1, 1, 16, 1, 741),
    ("pooler", 8): four(1, 1, 16, 1, 229),
    ("pooler", 16): four(2, 2, 8, 1, 113),
    ("o", 1): four(1, 2, 8, 1, 229),
    ("o", 8): four(1, 2, 8, 1, 229),
    ("o", 16): four(2, 1, 4, 1, 1123),
    ("unpooler", 8): four(1, 2, 8, 4, 101),
    ("unpooler", 16): four(2, 2, 4, 1, 49),
}
# r8 (unpooler m=1/8): VE (OB 9) vs RS (OB 25: records by TMA, read after the loop)
CANDS[("unpooler", 1)] = [("r8", 16, 9), ("r8", 16, 25), ("r8", 32, 9), ("r8", 32, 25), ("r8", 32, 1)]
CANDS[("unpooler", 8)] = CANDS[("unpooler", 8)] + [("r8", 16, 9), ("r8", 16, 25), ("r8", 32, 9), ("r8", 32, 25)]
# m=16: two strips per CTA (WR = 2, code bit 11) share their x fragments through L1 (x traffic is the big m=16 cost)
WR2 = 1 << 11
CANDS[("qkv_gate", 16)] = CANDS[("qkv_gate", 16)] + [rd(2, 1, 4, 4, 50275 | V | WR2)]
CANDS[("pooler", 16)] = CANDS[("pooler", 16)] + [rd(2, 2, 8, 1, 113 | V | WR2), rd(2, 2, 8, 1, 113 | V | WR2 | VEI)]
CANDS[("o", 16)] = CANDS[("o", 16)] + [rd(2, 1, 4, 1, 1123 | V | WR2)]
CANDS[("unpooler", 16)] = CANDS[("unpooler", 16)] + [rd(2, 2, 4, 1, 49 | V | WR2)]
