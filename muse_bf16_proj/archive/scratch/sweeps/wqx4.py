# sweep wqx4: pooler m=128 with wqx S = 4 (128-row tiles x K/4, LL epilogue; never measured on the H200) vs lt; the
# unpooler m=128 wqx S = 2 pick for reference.
NAME = "wqx4"
E2L, X, E1 = 134610944, 4096, 131072
CANDS = {
    ("pooler", 128): [('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5)), ('wqx', 4, 3, 4, E2L), ('wqx', 4, 3, 4, E2L | X), ('wqx', 3, 3, 4, E2L | X)],
    ("unpooler", 128): [('wqx', 4, 3, 2, E2L | X), ('lt', 3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],
}
