# v104 cands: v103 + m=32 ring configs from sweep f11h (H200 2016ae103c4d4848, same-run tuner us): unpooler (1,12,12)
# 18.11-18.2 vs pick 18.6, pooler (2,12,20) 18.66 vs (2,12,12) 18.8, qkv (3,16,16) 14.11 vs (3,16,12) 14.2; losers
# pruned (rd MT=4 pooler m=32, cluster-11 qkv m=32, CL=2 unpooler m=32). F11R (records inline after unit 0) for the
# pooler m=1/8/16 if sweep f11r says so (env F11R=1). Build:
#   WQX_SRC=scratch/agent_m128b/wqx_body_probe3.cu GEN=make_f11r.py F11R_BASE=make_rqzc8.py RQZC8_BASE=agent_m256/make_rtzy.py \
#   RTZY_BASE=agent_router4/make_rtz.py RTZ_BASE=make_wqx.py WQX_BASE=make_r8ri.py python3 scratch/make_from_cands.py v104 scratch/v104_cands.txt
import ast, os, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
c = load('scratch/v103_cands.txt')
drop = {('pooler', 32): [('rd', 4, 1, 8, 1, 1635), ('rd', 4, 1, 8, 1, 1059)],
        ('unpooler', 32): [('wq', 32, 1, 2, 4, 4, 2, 1, 1), ('wq', 32, 1, 2, 4, 4, 2, 1, 1, 0, 0, 1)],
        ('qkv_gate', 32): [('wq', 32, 1, 11, 2, 4, 2, 1, 1), ('wq', 32, 1, 11, 2, 3, 2, 1, 1), ('wq', 32, 1, 11, 2, 4, 2, 1, 1, 0, 0, 1),
                           ('wq', 32, 1, 11, 2, 3, 2, 1, 1, 0, 0, 1)]}
for k, l in drop.items():
    for x in l:
        assert x in c[k], (k, x)
        c[k].remove(x)
add = {('pooler', 32): [('wq', 32, 1, 2, 12, 20, 1, 4, 1), ('wq', 32, 1, 2, 12, 16, 1, 4, 1)],
       ('unpooler', 32): [('wq', 32, 1, 1, 12, 12, 1, 4, 1), ('wq', 32, 1, 1, 12, 16, 1, 4, 1)],
       ('qkv_gate', 32): [('wq', 32, 1, 3, 16, 16, 1, 4, 1)],
       ('o', 16): [('rd', 2, 4, 4, 1, 8392801)]}   # sweep wr1 (H200 aad46ad217a4425f): 4 strips / CTA, ST 4: 8.99 vs 9.31
F, R = 1 << 21, 1 << 29
if os.environ.get('F11R'):
    add[('pooler', 1)] = [('rd', 1, 1, 16, 1, F | R | 229), ('rd', 1, 1, 16, 1, F | R | 37), ('rd', 1, 1, 16, 1, F | 229)]
    add[('pooler', 8)] = [('rd', 1, 1, 16, 1, F | R | 229), ('rd', 1, 1, 16, 1, F | R | 37), ('rd', 1, 1, 16, 1, F | 229)]
    add[('pooler', 16)] = [('rd', 2, 2, 8, 1, F | R | 97), ('rd', 2, 2, 8, 1, F | 113)]
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v104: v103 + m=32 ring configs' + (' + F11R pooler' if os.environ.get('F11R') else '') + '\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
print(sum(len(v) for v in c.values()), 'candidates')
