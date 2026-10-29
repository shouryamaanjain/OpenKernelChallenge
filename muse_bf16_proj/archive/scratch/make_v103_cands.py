# v103 cands: v102 + wqx XPF main line (probe #3 snapshot scratch/agent_m128b/wqx_body_probe3.cu; H200 e941e8602c9046f6 /
# f0a0eb1a5d794a97: (4,3) XPF 16.42-16.51 vs main 16.61-16.64 vs lt 17.15-17.38 t) + rtzy router m=256 (probe a117ee4361c14fec:
# 6.18 vs rtz 6.34-6.40) + zero-free S=8 rqzc router m=8/16 (router4, H100 tie; robust). Build:
#   WQX_SRC=scratch/agent_m128b/wqx_body_probe3.cu GEN=make_rqzc8.py RQZC8_BASE=agent_m256/make_rtzy.py \
#   RTZY_BASE=agent_router4/make_rtz.py RTZ_BASE=make_wqx.py WQX_BASE=make_r8ri.py python3 scratch/make_from_cands.py v103 scratch/v103_cands.txt
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v102_cands.txt')
E2L, X, E1 = 134610944, 4096, 131072
c[('unpooler', 128)] = [ch for ch in c[('unpooler', 128)] if ch[0] != 'wqx'] + \
    [('wqx', 4, 3, 2, E2L | X), ('wqx', 4, 3, 2, E2L), ('wqx', 3, 3, 2, E2L | X), ('wqx', 5, 8, 2, E1)]
add = {('router', 256): [('rtzy', 2, 8, 7, 2, 3, 1, 0, 641), ('rtzy', 2, 8, 6, 2, 3, 1, 0, 1152)],
       ('router', 8): [('rqzc', 1, 8, 16, 4, 0, 1, 2)],
       ('router', 16): [('rqzc', 2, 8, 16, 4, 0, 1, 2)]}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v103: v102 + wqx XPF + rtzy m=256 + rqzc S=8 zero-free\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
