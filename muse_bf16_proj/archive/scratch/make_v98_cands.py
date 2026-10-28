# v98 cands: v97 + router candidates on the zero-free split (split_nz, no zero codes: both 13-bit windows keep all 16
# exponent values; the zero-coded lo window failed on ~22% of weight seeds, split_nz on ~2%)
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v97_cands.txt')
add = {
    ('router', 1): [('rqz1', 16, 4)],
    ('router', 8): [('rqzc', 1, 16, 8, 4, 4096, 1, 3), ('rqzc', 1, 16, 8, 4, 0, 1, 3)],
    ('router', 16): [('rqzc', 2, 16, 8, 4, 8, 1, 3), ('rqzc', 2, 16, 8, 4, 2048, 1, 3)],
    ('router', 32): [('rqzc', 4, 16, 8, 8, 2304, 1, 3)],
}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v98: v97 + router rqz1 / rqzc on the zero-free split (split_nz)\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
