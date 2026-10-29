# v106 cands: v105 with candidates pruned where the judge evidence over v90+ runs (scratch/route_judge.py: mean
# SGLang / ours per picked route) shows them losing while the in-prepare tuner sometimes picks them (v105: pooler m=128
# wq picked at 24.35 vs lt 24.54 tuner -> judge 21.09 vs lt ~19.7-20.2). Robust fallbacks (HZC / zero-free router codes,
# lt for m=128 / 256) stay. Build: same chain as v104 / v105.
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v105_cands.txt')
keep = {
    ('pooler', 128): [('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))],
    ('o', 32): [('ol', 32), ('wq', 32, 1, 1, 16, 16, 1, 4, 1), ('wq', 32, 1, 1, 16, 16, 1, 4, 1, 0, 0, 1)],
    ('router', 8): [('rqzc', 1, 16, 8, 4, 4096, 1, 3), ('rqzc', 1, 16, 8, 4, 0, 1, 3), ('rqzc', 1, 8, 16, 4, 0, 1, 2), ('rrt', 16, 8, 1)],
    ('router', 16): [('rrt', 16, 8, 2308), ('rrt', 16, 8, 2820), ('rqzc', 2, 16, 8, 4, 2048, 1, 3), ('rqzc', 2, 8, 16, 4, 0, 1, 2)],
    ('router', 32): [('rtc2', 32, 16, 8, 64), ('rqzc', 4, 16, 8, 8, 2304, 1, 3), ('rqzc', 4, 16, 8, 8, 2432, 1, 3)],
    ('router', 128): [('rtz', 1, 8, 8, 1, 3, 1, 0, 128), ('rtz', 1, 8, 8, 1, 3, 1, 0, 129), ('rtc2', 64, 8, 8, 64)],
    ('router', 256): [('rtzy', 2, 8, 7, 2, 3, 1, 0, 641), ('rtzy', 2, 8, 6, 2, 3, 1, 0, 1152), ('rtz', 2, 8, 7, 2, 3, 1, 0, 129),
                      ('rtz', 2, 8, 6, 2, 3, 1, 0, 128), ('rtw', 128, 32, 8, 6)],
    ('unpooler', 128): [('lt', 3, (66, 18, 1, 0, 0, 4, 35, 0, 5)), ('wqx', 4, 3, 2, 134615040), ('wqx', 4, 3, 2, 134610944),
                        ('wqx', 3, 3, 2, 134615040), ('wqx', 5, 8, 2, 131072)],
}
for k, l in keep.items():
    for x in l: assert x in c[k], (k, x)
    c[k] = list(l)
open(sys.argv[1], 'w').write('# v106: v105 pruned by judge evidence\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
