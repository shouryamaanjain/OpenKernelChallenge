# v107 cands: v106 + rd (4,1,4,1, V | 3171) for o m=32 (H100 wr2: 10.91 vs ol 11.39 tuner; H200 probe_m32b 4.61 vs ol
# 4.54 t, never offered to the judge's tuner). Build: same chain as v104-v106.
import ast, sys, pprint
src = open('scratch/v106_cands.txt').read()
c = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
x = ('rd', 4, 1, 4, 1, 8391779)
if x not in c[('o', 32)]: c[('o', 32)].append(x)
open(sys.argv[1], 'w').write('# v107: v106 + rd o m=32\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
