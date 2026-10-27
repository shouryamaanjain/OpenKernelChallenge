# local: VE + RS with no record transfer (probe build -DRD_RS_NOREC): is the record the first-unit delay?
NAME = "tl9"
V, RS = 1 << 23, 1 << 31
NOESC = 1 << 27
CANDS = {
    ("qkv_gate", 1): [("rd", 1, 1, 16, 1, 117 | V | RS), ("rd", 1, 1, 16, 1, 117 | NOESC)],
}
