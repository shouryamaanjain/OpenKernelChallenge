# v102 cands: v101 (wqx unpooler m=128) + rtz router m=128 / 256 (agent router4; H200 probe 343e8df89f75485a, t):
# m=128 (1,8,8,1,3,1,0,128) 4.48 / (..,129) 4.54 vs rtc2 4.93; m=256 (2,8,7,2,3,1,0,129) 6.75 / (2,8,6,2,3,1,0,128) 6.78
# vs rtwp 6.94 / rtw 6.98. Build: WQX_SRC=scratch/agent_m128b/wqx_body_probe2.cu GEN=agent_router4/make_rtz.py
# RTZ_BASE=make_wqx.py WQX_BASE=make_r8ri.py python3 scratch/make_from_cands.py v102 scratch/v102_cands.txt
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v101_cands.txt')
add = {('router', 128): [('rtz', 1, 8, 8, 1, 3, 1, 0, 128), ('rtz', 1, 8, 8, 1, 3, 1, 0, 129)],
       ('router', 256): [('rtz', 2, 8, 7, 2, 3, 1, 0, 129), ('rtz', 2, 8, 6, 2, 3, 1, 0, 128)]}
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v102: v101 + rtz router m=128/256\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
