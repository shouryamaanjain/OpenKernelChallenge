import sys, json, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
for ci, case in enumerate(cases['benchmarks']):
    nw, n16only, n = 0, 0, 200
    for seed in range(n):
        c = dict(case); c['seed'] = 9000 + seed
        d = ref.generate_input(**c, device='cpu')
        ids = d['topk_ids'] - d['config']['local_start']
        ids = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(ids.flatten(), minlength=32)
        if (cnt >= 9).any():
            nw += 1
            if (cnt <= 16).all() and int((cnt >= 9).sum()) <= 2: n16only += 1
    print(f"{case.get('load', ci)!s:12s} bs {case['bs']:3d}: reps with a W expert {100*nw/n:5.1f}% (of which only <=2 experts of 9-16 tokens: {100*n16only/n:5.1f}%)")
