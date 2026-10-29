# agent_router4: <base cands> + r8 XF (x-first) variants for unpooler m=1 / m=8
import ast, sys, pprint
src = open(sys.argv[1]).read()
c = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
add = {('unpooler', 1): [('r8', 16, 129), ('r8', 32, 129), ('r8', 16, 137), ('r8', 32, 137), ('r8', 16, 201), ('r8', 32, 233)],
       ('unpooler', 8): [('r8', 16, 129), ('r8', 32, 137), ('r8', 16, 201), ('r8', 32, 169)]}
for k, l in add.items():
    for x in l:
        if x not in c[k]:
            c[k].append(x)
open(sys.argv[2], 'w').write('# ' + sys.argv[1] + ' + r8 XF unpooler m=1/8 (agent_router4)\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
