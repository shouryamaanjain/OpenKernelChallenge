# v94t cands: v92c cands + SWE (rd code bit 37: VE corrections by a side warp) variants of the VE rd picks
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
B = 1 << 37
c = load('scratch/v92c_cands.txt')
add = {
    ('qkv_gate', 1): [('rd', 1, 1, 16, 1, 8389349 | B), ('rd', 1, 1, 16, 1, 8388725 | B), ('rd', 1, 1, 16, 1, 8388709 | B)],
    ('qkv_gate', 8): [('rd', 1, 1, 16, 1, 8389349 | B), ('rd', 1, 1, 16, 1, 8388709 | B)],
    ('qkv_gate', 16): [('rd', 2, 1, 4, 4, 8438883 | B)],
    ('pooler', 1): [('rd', 1, 1, 16, 1, 8389349 | B), ('rd', 1, 1, 16, 1, 8388645 | B), ('rd', 1, 1, 16, 1, 8388837 | B)],
    ('pooler', 8): [('rd', 1, 1, 16, 1, 8388837 | B), ('rd', 1, 1, 16, 1, 8388645 | B)],
    ('pooler', 16): [('rd', 2, 2, 8, 1, 8388721 | B), ('rd', 2, 2, 8, 1, 8388657 | B)],
    ('o', 1): [('rd', 1, 2, 8, 1, 8388837 | B), ('rd', 1, 2, 8, 1, 8388709 | B)],
    ('o', 8): [('rd', 1, 2, 8, 1, 8388837 | B)],
    ('o', 16): [('rd', 2, 1, 4, 1, 8389731 | B)],
    ('unpooler', 8): [('rd', 1, 2, 8, 4, 8388709 | B)],
    ('unpooler', 16): [('rd', 2, 2, 4, 1, 8388657 | B)],
}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v94t: v92c + SWE variants (rd code bit 37)\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
