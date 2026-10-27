# sweep wqe2 (H200): wq inline escape records (RI, tuple field 11) vs the separate record array, m=32 and m=128 picks,
# plus the no-records diagnostic (16384 | 256) for the size of the prize; lt / dg picks for reference at m=128
NAME = "wqe2"
def wq(*t, abl=0, ri=0): return ("wq",) + t + (0, abl, ri)
def four(*t): return [wq(*t), wq(*t, ri=1), wq(*t, abl=256), wq(*t, abl=16384 | 256)]
CANDS = {
    ("qkv_gate", 32): four(32, 1, 12, 2, 3, 2, 1, 1),
    ("pooler", 32): four(32, 1, 2, 12, 12, 1, 4, 1),
    ("unpooler", 32): four(32, 1, 1, 16, 8, 1, 4, 1),
    ("qkv_gate", 128): four(128, 1, 3, 8, 8, 1, 4, 1) + [("dg", 128, 80, 4, 107)],
    ("pooler", 128): four(128, 1, 2, 12, 8, 1, 4, 1) + [("lt", 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))],
    ("unpooler", 128): four(128, 1, 1, 12, 8, 1, 4, 1) + [("lt", 3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],
}
# rx (x resident in smem, in-loop escape patching): records inline after unit 0 (tuple field 6 = 1) vs the record array
CANDS[("o", 32)] = [("ol", 32), ("rx", 4, 1, 4, 1, 4), ("rx", 4, 1, 4, 1, 4, 1)]
CANDS[("o", 16)] = [("rd", 2, 1, 4, 1, 1123 | (1 << 23)), ("rx", 2, 1, 8, 1, 4), ("rx", 2, 1, 8, 1, 4, 1)]
CANDS[("pooler", 16)] = [("rd", 2, 2, 8, 1, 113 | (1 << 23)), ("rx", 2, 2, 4, 2, 4), ("rx", 2, 2, 4, 2, 4, 1)]
# rx at the other m=16 shapes (x resident in smem shared by WR strips; the m=16 x traffic is the big local cost)
CANDS[("unpooler", 16)] = [("rd", 2, 2, 4, 1, 49 | (1 << 23)), ("rx", 2, 2, 2, 2, 8), ("rx", 2, 2, 2, 2, 8, 1)]
CANDS[("qkv_gate", 16)] = [("rd", 2, 1, 4, 4, 50275 | (1 << 23)), ("rx", 2, 2, 4, 4, 4), ("rx", 2, 2, 4, 4, 4, 1), ("rx", 2, 2, 4, 2, 4, 1)]
