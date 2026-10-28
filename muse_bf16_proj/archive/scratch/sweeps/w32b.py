# sweep w32b (H200): pooler / unpooler m=32 W ring shapes. The wq loop is balanced but streams 50 MB at ~3.8 TB/s
# (wqtl1 timelines); bigger / deeper W rings (6 KB TMA copies today) vs the picks; sab for unpooler (m32d winner)
NAME = "w32b"
def wq(*t): return ("wq",) + t
CANDS = {
    ("pooler", 32): [wq(32, 1, 2, 12, 12, 1, 4, 1), wq(32, 1, 2, 16, 8, 1, 4, 1), wq(32, 1, 2, 20, 8, 1, 4, 1), wq(32, 1, 2, 24, 8, 1, 4, 1),
                     wq(32, 1, 2, 24, 12, 1, 4, 1), wq(32, 1, 2, 12, 12, 11, 1, 1), wq(32, 1, 2, 16, 12, 11, 1, 1),
                     wq(32, 1, 2, 24, 12, 2, 4, 1), wq(32, 1, 2, 16, 16, 1, 4, 1), wq(32, 1, 2, 4, 12, 21, 4, 1)],
    ("unpooler", 32): [wq(32, 1, 1, 16, 8, 1, 4, 1), wq(32, 1, 1, 20, 8, 1, 4, 1), wq(32, 1, 1, 24, 8, 1, 4, 1), 
                       wq(32, 1, 1, 24, 12, 1, 4, 1), wq(32, 1, 1, 16, 8, 11, 1, 1), wq(32, 1, 1, 24, 8, 11, 1, 1), wq(32, 1, 1, 24, 8, 2, 4, 1),
                       wq(32, 1, 1, 4, 8, 21, 4, 1)],
}
