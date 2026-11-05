import sys, json, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
for ci, case in enumerate(cases['benchmarks']):
    rows = []
    for seed in range(100):
        c = dict(case); c['seed'] = 9000 + seed
        d = ref.generate_input(**c, device='cpu')
        ids = d['topk_ids'] - d['config']['local_start']
        ids = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(ids.flatten(), minlength=32)
        ne = int((cnt > 0).sum()); pairs = int(cnt.sum())
        a8 = int(((cnt > 0) & (cnt <= 8)).sum()); w16 = int(((cnt > 8) & (cnt <= 16)).sum()); wbig = int((cnt > 16).sum())
        rows.append((ne, pairs, a8, w16, wbig, int(cnt.max())))
    t = torch.tensor(rows, dtype=torch.float)
    med = t.median(0).values; mn = t.min(0).values; mx = t.max(0).values
    print(f"bs {case['bs']:3d}: experts {med[0]:.0f} [{mn[0]:.0f}-{mx[0]:.0f}] pairs {med[1]:.0f} A8 {t[:,2].mean():.1f} W9-16 {t[:,3].mean():.1f} W17+ {t[:,4].mean():.1f} max/expert {med[5]:.0f} [{mn[5]:.0f}-{mx[5]:.0f}]  bytes floor@4.5TB/s {t[:,0].mean()*28.3/4.5:.1f}us")
