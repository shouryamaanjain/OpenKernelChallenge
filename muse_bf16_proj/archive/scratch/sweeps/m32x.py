# sweep m32x: m=32 pooler / unpooler with 128-row tiles (NWG=2: x re-reads halved) and small rings (2 CTAs per SM, so
# cluster-4 K-split grids of 128 CTAs are co-resident), vs the current winners
NAME = "m32x"
CANDS = {
    ("pooler", 32): [("wq", 32, 1, 2, 12, 12, 1, 4, 1), ("wq", 32, 1, 2, 16, 8, 1, 4, 1),
                     ("wq", 32, 2, 4, 6, 6, 1, 1, 1), ("wq", 32, 2, 4, 6, 6, 2, 1, 1), ("wq", 32, 2, 4, 4, 8, 1, 1, 1),
                     ("wq", 32, 2, 4, 8, 8, 1, 1, 1), ("wq", 32, 2, 4, 6, 6, 1, 2, 1), ("wq", 32, 2, 2, 8, 8, 1, 2, 1)],
    ("unpooler", 32): [("wq", 32, 1, 1, 16, 8, 1, 4, 1), ("wq", 32, 1, 2, 4, 4, 2, 1, 1),
                       ("wq", 32, 2, 2, 6, 6, 1, 1, 1), ("wq", 32, 2, 2, 6, 6, 2, 1, 1), ("wq", 32, 2, 2, 8, 8, 1, 1, 1),
                       ("wq", 32, 2, 2, 6, 6, 1, 2, 1), ("wq", 32, 2, 1, 8, 8, 1, 2, 1), ("wq", 32, 2, 2, 4, 8, 1, 1, 1)],
}
