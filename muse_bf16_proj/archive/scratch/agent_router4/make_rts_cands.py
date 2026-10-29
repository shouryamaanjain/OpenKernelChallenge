# agent_router4: candidates = <base cands file> + rts small-m router candidates for m = 8 / 16 / 32 (T = bucket, plus
# T = 16 at m = 8; OPT 128 W-tile-fastest vs 0 K-fastest); the in-run tuner compares them with rqzc / rrt / rrz / rtc2.
# usage: python3 scratch/agent_router4/make_rts_cands.py <base cands> <out cands>
import ast, sys, pprint
src = open(sys.argv[1]).read()
c = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
add = {('router', 8): [('rts', 8, 8, 0, 128), ('rts', 8, 8, 0, 0), ('rts', 16, 8, 0, 128)],
       ('router', 16): [('rts', 16, 8, 0, 128), ('rts', 16, 8, 0, 0)],
       ('router', 32): [('rts', 32, 8, 0, 128), ('rts', 32, 8, 0, 0)]}
for k, l in add.items():
    for x in l:
        if x not in c[k]:
            c[k].append(x)
open(sys.argv[2], 'w').write('# ' + sys.argv[1] + ' + rts router m=8/16/32 (agent_router4)\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
