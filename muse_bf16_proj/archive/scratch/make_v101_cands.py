# v101 cands: v98 + wqx (agent m128b, src/wqx_body.cu snapshot) for unpooler m=128: 128-row CTAs x K/2 cluster pairs,
# register-decoded 12-bit weights as the wgmma A operand. H200 probe #2 (f98c0f3087134ad9, t): CH2+ST+LF (4,3) 16.54,
# (3,3) 16.77, +STAG 16.83, CH1+ST (5,8) 16.86 vs lt 17.50 / mm 17.92.
# Built with WQX_SRC=scratch/agent_m128b/wqx_body_probe2.cu GEN=make_wqx.py (the probe's kernel snapshot).
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v98_cands.txt')
LF2, E1 = 134610944, 131072   # CH2 + ST + LF; CH1 + ST
add = {('unpooler', 128): [('wqx', 4, 3, 2, LF2), ('wqx', 3, 3, 2, LF2), ('wqx', 4, 3, 2, LF2 | 8388608), ('wqx', 5, 8, 2, E1)]}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v101: v98 + wqx unpooler m=128\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
