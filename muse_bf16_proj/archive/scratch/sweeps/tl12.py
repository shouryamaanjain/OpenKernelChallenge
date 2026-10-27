# timeline probe tl12 (H200): do the exact record schemes reach the no-escape timeline? qkv m=1 (CP2 117, NE 741) and
# pooler m=1 (NE 741): VE (register records), RS (bit 31, TMA records), VEI (33, inline after unit 0), VEI + VEG (34)
# and the escape-free diagnostic (27, inexact: timed only)
NAME = "tl12"
V, RS, VEI, VEG, NOESC = 1 << 23, 1 << 31, 1 << 33, 1 << 34, 1 << 27
def rd(code): return ("rd", 1, 1, 16, 1, code)
CANDS = {
    ("qkv_gate", 1): [rd(117 | V), rd(117 | V | RS), rd(117 | V | VEI), rd(117 | NOESC), rd(741 | V), rd(741 | V | VEI | VEG)],
    ("pooler", 1): [rd(741 | V), rd(741 | V | RS), rd(741 | V | VEI), rd(741 | V | VEI | VEG), rd(741 | NOESC)],
}
