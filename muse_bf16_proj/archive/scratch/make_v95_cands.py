# v95 cands: v94t cands minus the SWE variants that lost on the H200 (v94 job 820105f938244be4; keep qkv m=1
# ('rd', 1, 1, 16, 1, 137447342197), the pick) + x-traffic variants for m = 8 / 16: more strips per CTA (WR, code bits
# 11-12) and cluster K splits, so a CTA's x slice feeds more weight rows (x through L2 was 32-64 MB per call at m=16)
import ast, sys, pprint
def load(p):
    src = open(p).read()
    return ast.literal_eval(src[src.index('{'):src.rindex('}') + 1])
B = 1 << 37
c = load('scratch/v94t_cands.txt')
for k in list(c):
    c[k] = [x for x in c[k] if not (x[0] == 'rd' and len(x) > 5 and (x[5] >> 37) & 1 and not (k == ('qkv_gate', 1) and x[5] == 137447342197))]
WR2, WR4 = 2048, 4096
add = {
    ('pooler', 16): [('rd', 2, 2, 8, 1, 8388721 | WR2), ('rd', 2, 2, 4, 2, 8388721 | WR4), ('rd', 2, 2, 4, 2, 8388721 | WR2),
                     ('rd', 2, 2, 4, 1, 8388721 | WR4 | WR2 * 0)],
    ('unpooler', 16): [('rd', 2, 2, 4, 1, 8388657 | WR2), ('rd', 2, 2, 4, 1, 8388657 | WR4)],
    ('o', 16): [('rd', 2, 1, 4, 1, 8389731 | WR2), ('rd', 2, 1, 4, 1, 8389731 | WR4)],
    ('pooler', 8): [('rd', 1, 1, 16, 1, 229 | WR2), ('rd', 1, 1, 16, 1, 8388837 | WR2)],
    ('qkv_gate', 8): [('rd', 1, 1, 8, 2, 8389349 | WR2)],
    ('o', 8): [('rd', 1, 2, 8, 1, 12583141 | WR2), ('rd', 1, 2, 8, 1, 12583141 | WR4)],
}
# pooler m=16 WR4 with S=1 (64 CTAs) is not a full-GPU grid: drop it
add[('pooler', 16)] = [x for x in add[('pooler', 16)] if not (x[4] == 1 and (x[5] >> 11) & 3 == 2)]
for k, l in add.items():
    for x in l:
        if x not in c[k]: c[k].append(x)
open(sys.argv[1], 'w').write('# v95: v94 (SWE only for qkv m=1) + WR / cluster x-traffic variants at m = 8 / 16\nCANDS = ' + pprint.pformat(c, width=200) + '\n')
n = sum(len(v) for v in c.values()); print(n, 'candidates')
