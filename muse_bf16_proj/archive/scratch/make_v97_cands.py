# v97 cands: v95 cands (x-traffic variants kept where they won) + rqzc with the hi zero code (OPT | 8192) for router
# m = 8 / 16 / 32: the judge's own router weights sometimes hold exact zeros in hi, which skipped every rqzc candidate
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v95_cands.txt')
add = {
    ('router', 8): [('rqzc', 1, 16, 8, 4, 12416, 1, 3), ('rqzc', 1, 16, 8, 4, 8320, 1, 3)],
    ('router', 16): [('rqzc', 2, 16, 8, 4, 8328, 1, 3), ('rqzc', 2, 16, 8, 4, 10368, 1, 3)],
    ('router', 32): [('rqzc', 4, 16, 8, 8, 10624, 1, 3)],
}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v97: v95 + rqzc hi-zero-code variants (router m = 8 / 16 / 32)\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
