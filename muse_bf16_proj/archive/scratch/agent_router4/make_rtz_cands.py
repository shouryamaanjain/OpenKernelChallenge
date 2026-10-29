# agent_router4: candidates = <base cands file> + rtz router candidates for m = 128 / 256 (placement variants included:
# OPT 129 tile-fastest plain launch, 65 K-fastest cluster-attribute launch, 1 K-fastest plain); the in-run tuner picks.
# usage: python3 scratch/agent_router4/make_rtz_cands.py <base cands> <out cands>
import ast, sys, pprint
src = open(sys.argv[1]).read()
c = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
add = {('router', 128): [('rtz', 1, 8, 8, 1, 3, 1, 0, 129), ('rtz', 1, 8, 8, 1, 3, 1, 0, 65), ('rtz', 1, 8, 8, 1, 0, 1, 0, 64)],
       ('router', 256): [('rtz', 2, 8, 6, 2, 3, 1, 0, 129), ('rtz', 2, 8, 6, 2, 3, 1, 0, 65), ('rtz', 2, 8, 7, 2, 3, 1, 0, 129)]}
for k, l in add.items():
    for x in l:
        if x not in c[k]:
            c[k].append(x)
open(sys.argv[2], 'w').write('# ' + sys.argv[1] + ' + rtz router m=128/256 (agent_router4)\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
