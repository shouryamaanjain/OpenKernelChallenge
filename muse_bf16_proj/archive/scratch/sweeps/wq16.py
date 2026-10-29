# sweep wq16: wq at m=16 (NT=16: 64-row tiles, x ring in shared memory, cluster K split) vs the rd picks: x traffic
# per call drops from ~64 MB (rd, x through L1 per strip) to ~16 MB (pooler CL2).
NAME = "wq16"
V = 1 << 23
def rd(mt, st, wk, cs, code): return ("rd", mt, st, wk, cs, code)
def wq(cl, ws, xs, nt=16): return ("wq", nt, 1, cl, ws, xs, 1, 4, 1)
CANDS = {
    ("pooler", 16): [rd(2, 2, 8, 1, V | 113), wq(2, 12, 12), wq(2, 12, 16), wq(2, 16, 16), wq(2, 12, 20), wq(2, 8, 16)],
    ("unpooler", 16): [rd(2, 2, 4, 1, V | 49), wq(1, 12, 12), wq(1, 12, 16), wq(1, 16, 16), wq(2, 12, 12), wq(2, 8, 16)],
    ("qkv_gate", 16): [rd(2, 1, 4, 4, V | 50275), wq(3, 16, 12), wq(3, 16, 16), wq(3, 12, 16)],
    ("o", 16): [rd(2, 4, 4, 1, 8392801), wq(1, 16, 16), wq(2, 8, 8)],
}
