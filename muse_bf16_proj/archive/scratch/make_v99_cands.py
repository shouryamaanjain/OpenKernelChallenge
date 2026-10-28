# v99 cands: v98 + SWQ (wq tuple field 11 == 2: side-warp escape corrections) variants of the m=32 wq picks
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v98_cands.txt')
add = {
    ('pooler', 32): [('wq', 32, 1, 2, 12, 12, 1, 4, 1, 0, 0, 2), ('wq', 32, 1, 2, 16, 8, 1, 4, 1, 0, 0, 2)],
    ('unpooler', 32): [('wq', 32, 1, 1, 16, 8, 1, 4, 1, 1, 0, 2), ('wq', 32, 1, 1, 16, 8, 1, 4, 1, 0, 0, 2)],
    ('qkv_gate', 32): [('wq', 32, 1, 3, 16, 12, 1, 4, 1, 0, 0, 2), ('wq', 32, 1, 12, 2, 3, 2, 1, 1, 0, 0, 2)],
    ('o', 32): [('wq', 32, 1, 1, 16, 16, 1, 4, 1, 0, 0, 2)],
}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v99: v98 + wq SWQ (side-warp escapes) at m = 32\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
