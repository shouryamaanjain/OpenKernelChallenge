# sweep ri1 (H200): r8 with inline VE records (OB bit 5 = 32: records ride after each warp's units in the same DRAM
# span) vs the current unpooler-slice picks at m=1 / 8; + chunked-W wq for unpooler m=32 (wg1 winner) vs the pick.
NAME = "ri1"
CANDS = {
    ("unpooler", 1): [("r8", 16, 9), ("r8", 16, 41), ("r8", 32, 41), ("r8", 32, 9), ("r8", 16, 25), ("rd", 1, 2, 8, 4, 101)],
    ("unpooler", 8): [("r8", 16, 9), ("r8", 16, 1), ("r8", 16, 41), ("r8", 32, 41), ("r8", 32, 9), ("rd", 1, 2, 8, 4, 101)],
    ("unpooler", 32): [("wq", 32, 1, 1, 16, 8, 1, 4, 1), ("wq", 32, 1, 1, 3, 8, 1, 4, 1, 0, 0, 0, 2)],
}
