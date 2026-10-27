# local: o m=1 RS alone (crash isolation)
NAME = "tl7c"
V, P, RS = 1 << 23, 1 << 22, 1 << 31
CANDS = {
    ("o", 1): [("rd", 1, 2, 8, 1, 229 | V | P), ("rd", 1, 2, 8, 1, 229 | V | RS)],
}
