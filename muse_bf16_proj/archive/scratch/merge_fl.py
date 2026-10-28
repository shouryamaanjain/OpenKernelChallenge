# v93 cands = v92c cands + the fl candidates of scratch/agent_fl/fl_cands.txt (qkv_gate / pooler / o at m = 1 / 8)
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
base, fl = load('scratch/v92c_cands.txt'), load('scratch/agent_fl/fl_cands.txt')
for key, lst in fl.items():
    for c in lst:
        if c[0] == 'fl' and c not in base[key]:
            base[key].append(c)
with open(sys.argv[1], 'w') as f:
    f.write('# v93: v92c cands + fl (src/fl.cu) small-m candidates\nCANDS = ' + pprint.pformat(base, width=200) + '\n')
print(sum(c[0] == 'fl' for l in base.values() for c in l), 'fl candidates')
