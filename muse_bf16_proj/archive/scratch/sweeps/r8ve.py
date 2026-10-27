# sweep r8ve: unpooler slice m=1/8: r8 with VE (OB bit 3) vs the in-loop escape patch, plus rd picks
NAME = "r8ve"
V = 1 << 23
CANDS = {
    ("unpooler", 1): [("r8", 16, 1), ("r8", 16, 9), ("r8", 32, 9), ("r8", 8, 9), ("rd", 1, 2, 8, 4, 101)],
    ("unpooler", 8): [("r8", 16, 1), ("r8", 16, 9), ("r8", 32, 9), ("r8", 8, 9), ("rd", 1, 2, 8, 4, 101 | V)],
}
