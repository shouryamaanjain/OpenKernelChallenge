import json, csv, math, sys
R = '/tmp/claude-1000/-home-ubuntu-okc-work-muse-bf16-proj/ef5f949b-25fd-4acd-af37-1d748425c415/scratchpad/'
# ours (v45 judge) per shape: (load, layer) -> (sglang, ours)
ours = {}
for line in open(R + 'runs/v45_tab.txt') if False else []: pass
import subprocess
out = subprocess.run(['python3', 'scratch/tab.py', 'submit_sub_v45.json'], capture_output=True, text=True).stdout
for l in out.splitlines():
    p = l.split()
    if 'sglang=' in l and 'm=' in l:
        load = p[0] + ' ' + p[1]; layer = p[2]
        sg = float(l.split('sglang=')[1].split()[0]); us = float(l.split('ours=')[1].split()[0])
        ours[(load, layer)] = (sg, us)
nat = {}
for r in csv.DictReader(open(R + 'nathen/results_v18_shapes.csv')):
    nat[(r['load'], r['layer'])] = (float(r['baseline_us']), float(r['solution_us']))
loads = ['decode 1', 'decode 16', 'decode 32', 'verify 1', 'verify 16', 'verify 32']
layers = ['qkv_gate', 'o', 'pooler', 'unpooler', 'router']
def score(times):   # times[(load, layer)] = our time; sglang from ours
    sps = []
    for L in loads:
        sg = sum(ours[(L, l)][0] for l in layers); t = sum(times[(L, l)] for l in layers)
        sps.append(sg / t)
    return math.exp(sum(map(math.log, sps)) / 6), sps
base = {k: v[1] for k, v in ours.items()}
print('v45      %.4f' % score(base)[0], ' '.join('%.3f' % s for s in score(base)[1]))
# best of both: their time scaled to our sglang baseline via their speedup
bob = {k: min(base[k], ours[k][0] / (nat[k][0] / nat[k][1])) for k in base}
print('bestboth %.4f' % score(bob)[0], ' '.join('%.3f' % s for s in score(bob)[1]))
natt = {k: ours[k][0] / (nat[k][0] / nat[k][1]) for k in base}
print('nathen   %.4f' % score(natt)[0], ' '.join('%.3f' % s for s in score(natt)[1]))
# scenario: m=128/256 compressed wgmma at projected judge times
proj = dict(bob)
proj.update({('verify 16', 'pooler'): 14.6, ('verify 16', 'unpooler'): 14.6, ('verify 16', 'qkv_gate'): 9.5, ('verify 16', 'o'): 5.8,
             ('verify 32', 'pooler'): 21.4, ('verify 32', 'unpooler'): 21.4, ('verify 32', 'qkv_gate'): 12.4, ('verify 32', 'o'): 6.9})
print('bob+wq   %.4f' % score(proj)[0], ' '.join('%.3f' % s for s in score(proj)[1]))
proj2 = dict(bob)
proj2.update({('verify 16', 'pooler'): 16.5, ('verify 16', 'unpooler'): 16.0, ('verify 16', 'qkv_gate'): 11.0, ('verify 16', 'o'): 6.3,
             ('verify 32', 'pooler'): 22.5, ('verify 32', 'unpooler'): 22.0, ('verify 32', 'qkv_gate'): 14.0, ('verify 32', 'o'): 7.8})
print('bob+wq_conservative %.4f' % score(proj2)[0], ' '.join('%.3f' % s for s in score(proj2)[1]))
# ideal 12-bit memory-bound small m: judge = 1.65 + bytes/4.5TB/s
dims = {'qkv_gate': (2304, 8192), 'o': (8192, 1024), 'pooler': (4096, 8192), 'unpooler': (8192, 4096), 'router': (256, 8192)}
ideal = dict(proj)
for L, m in [('decode 1', 1), ('decode 16', 16), ('decode 32', 32), ('verify 1', 8)]:
    for l in layers:
        n, k = dims[l]
        if l == 'unpooler' and m <= 8: n = 1024
        b = n * k * (1.5 if l != 'router' else 4)
        ideal[(L, l)] = min(ideal[(L, l)], 1.65 + b / 4.5e6)
print('ideal12  %.4f' % score(ideal)[0], ' '.join('%.3f' % s for s in score(ideal)[1]))
for L in loads:
    print(L, ' '.join('%s %.2f/%.2f/%.2f' % (l[:4], base[(L, l)], bob[(L, l)], ideal[(L, l)]) for l in layers))
