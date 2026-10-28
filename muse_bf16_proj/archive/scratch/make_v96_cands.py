# v96 cands: v95 + rd MT=4 at m=32 with the x slice shared by 2-4 strips per CTA (WR) and cluster K splits, so x
# through L2 drops from 128 MB (rd MT4 WR1, full K) to 32 MB (pooler / unpooler) / 8 MB (o)
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
V, WR2, WR4 = 8388608, 2048, 4096
c = load(sys.argv[1])
add = {
    ('pooler', 32): [('rd', 4, 1, 4, 2, 1635 | V | WR4), ('rd', 4, 1, 4, 2, 1059 | V | WR4), ('rd', 4, 2, 4, 2, 1635 | V | WR4)],
    ('unpooler', 32): [('rd', 4, 1, 4, 1, 1635 | V | WR4), ('rd', 4, 1, 4, 1, 1059 | V | WR4), ('rd', 4, 2, 4, 1, 1635 | V | WR4)],
    ('o', 32): [('rd', 4, 1, 4, 1, 1635 | V | WR4), ('rd', 4, 1, 4, 1, 1059 | V | WR4), ('rd', 4, 2, 4, 1, 1635 | V | WR4)],
    ('qkv_gate', 32): [('rd', 4, 1, 4, 2, 1635 | V | WR2)],
}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[2], 'w').write('# v96: v95 + rd MT4 WR / cluster variants at m = 32\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
