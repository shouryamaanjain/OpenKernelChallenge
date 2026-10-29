# sweep mimic1: does the judge's interleaving (SGLang's dense GEMM, then the L2 flush, then our replay) change the
# candidate ranking vs the in-prepare tuner (flush only)? Each shape is tuned twice (second pass: a dense BF16 torch.mm
# of the layer, SGLang's kernel stand-in, before every flush + replay; lines tagged [tune-mimic]). Shapes where the judge
# evidence disagreed with the tuner: pooler m=128 (lt vs wq), o m=32 (ol vs rx vs rd), router m=32 (rtc2 vs rqzc),
# unpooler m=128 (wqx vs lt), pooler m=1 (rd variants).
NAME = "mimic1"
V = 1 << 23
CANDS = {
    ("pooler", 128): [('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5)), ('wq', 128, 1, 2, 12, 8, 1, 4, 1)],
    ("o", 32): [('ol', 32), ('rx', 4, 1, 4, 1, 4, 1), ('rd', 4, 1, 4, 1, V | 3171), ('wq', 32, 1, 1, 16, 16, 1, 4, 1)],
    ("router", 32): [('rtc2', 32, 16, 8, 64), ('rqzc', 4, 16, 8, 8, 2304, 1, 3)],
    ("unpooler", 128): [('wqx', 4, 3, 2, 134615040), ('lt', 3, (66, 18, 1, 0, 0, 4, 35, 0, 5))],
    ("pooler", 1): [('rd', 1, 1, 16, 1, V | 741), ('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 16, 1, V | 229)],
}
