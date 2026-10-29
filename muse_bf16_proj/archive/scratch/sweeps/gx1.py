# sweep gx1: wqx GX (global reduce-scatter K split) for pooler m=128 (S = 4: 128 CTAs) and qkv m=128 (S = 7: 126 CTAs)
# vs the current picks (lt / dg), unpooler m=128 S = 2 (cluster pair) vs S = 4 GX for reference.
NAME = "gx1"
E2L, X = 134610944, 4096
CANDS = {
    ("pooler", 128): [('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5)), ('wqx', 4, 3, 4, E2L | X), ('wqx', 4, 3, 4, E2L), ('wqx', 3, 4, 4, E2L | X)],
    ("qkv_gate", 128): [('dg', 128, 80, 4, 107), ('wqx', 4, 3, 7, E2L | X), ('wqx', 4, 3, 7, E2L), ('wqx', 3, 4, 7, E2L | X), ('wqx', 4, 3, 6, E2L | X)],
    ("unpooler", 128): [('wqx', 4, 3, 2, E2L | X), ('lt', 3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],
}
