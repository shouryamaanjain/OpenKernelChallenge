# fl_cands.txt = scratch/agent_router3/rtx_cands.txt + fl candidates next to the rd ones (qkv_gate / pooler / o, m = 1 / 8)
# tuple ("fl", NW, SPC, UPS, R, XM, ESR, SO, OB), see scratch/agent_fl/make_fl.py
import ast
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
src = open(root + 'scratch/agent_router3/rtx_cands.txt').read()
C = ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
FL = {   # (NW, SPC, UPS, R, XM, ESR, SO, OB, PC, KL); XM 1 / 5: x in smem (stream at once / after stage 0), 0: L1 x, 8: x tiles
    ('qkv_gate', 1): [(16, 1, 1, 4, 5, 12, 0, 2, 0, 0), (16, 1, 1, 4, 1, 12, 0, 2, 0, 1), (16, 1, 1, 4, 0, 12, 0, 2, 0, 0),
                      (16, 1, 2, 2, 1, 12, 0, 2, 0, 0), (16, 1, 2, 2, 8, 12, 0, 2, 1, 0)],
    ('qkv_gate', 8): [(16, 1, 1, 4, 0, 12, 0, 2, 0, 0), (16, 1, 1, 4, 0, 12, 0, 2, 0, 1), (16, 1, 2, 2, 0, 12, 0, 2, 0, 0)],
    ('pooler', 1): [(16, 2, 2, 2, 1, 12, 0, 1, 0, 0), (16, 2, 2, 2, 1, 12, 0, 1, 0, 1), (16, 2, 2, 2, 5, 12, 0, 1, 0, 0),
                    (16, 2, 1, 4, 1, 12, 0, 1, 0, 0), (16, 2, 2, 2, 8, 12, 0, 1, 0, 0)],
    ('pooler', 8): [(16, 2, 2, 2, 0, 12, 0, 1, 0, 1), (16, 2, 2, 2, 0, 12, 0, 1, 0, 0), (16, 2, 2, 2, 1, 12, 0, 1, 0, 0),
                    (16, 2, 1, 4, 8, 12, 0, 1, 0, 0)],
    ('o', 1): [(16, 4, 1, 4, 1, 12, 0, 1, 0, 0), (16, 4, 1, 4, 5, 12, 0, 1, 0, 0), (16, 4, 2, 2, 1, 12, 0, 1, 0, 0)],
    ('o', 8): [(16, 4, 1, 4, 1, 12, 0, 1, 0, 0), (16, 4, 1, 4, 0, 12, 0, 1, 0, 0), (16, 4, 1, 4, 8, 12, 0, 1, 0, 0)],
}
for k, v in FL.items():
    C[k] = C[k] + [("fl",) + c for c in v]
out = ['# agent_fl: v91 candidates (agent_router3/rtx_cands.txt) + fl small-m candidates ("fl", NW, SPC, UPS, R, XM, ESR, SO, OB, PC, KL)',
       '# for qkv_gate / pooler / o at m = 1 / 8 (src/fl.cu, host scratch/agent_fl/flpack.py, generator agent_fl/make_fl.py)',
       'CANDS = {'] + [f'    {k!r}: {v!r},' for k, v in C.items()] + ['}']
open(root + 'scratch/agent_fl/fl_cands.txt', 'w').write('\n'.join(out) + '\n')
print(sum(len(v) for v in C.values()), "candidates;", sum(len(v) for v in FL.values()), "fl")
