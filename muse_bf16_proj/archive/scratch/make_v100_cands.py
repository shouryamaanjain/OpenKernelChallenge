# v100 cands: v98 + qkv m=32 wq with CL=4 and KQ=2/3 (448 / 320 threads at 64 registers: 2 CTAs per SM fit, so the
# 144-CTA grid runs in one wave on all 132 SMs instead of CL=3's 108 CTAs leaving 24 SMs idle)
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v98_cands.txt')
add = {('qkv_gate', 32): [('wq', 32, 1, 4, 9, 6, 1, 3, 1), ('wq', 32, 1, 4, 12, 6, 1, 3, 1), ('wq', 32, 1, 4, 8, 6, 1, 2, 1),
                          ('wq', 32, 1, 4, 12, 8, 1, 2, 1)]}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v100: v98 + qkv m=32 wq CL4 KQ2/3 (2 CTAs per SM)\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
