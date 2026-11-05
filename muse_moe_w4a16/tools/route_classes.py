import sys, json, torch, collections
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
cases = json.load(open('/work/muse_moe_w4a16/cases.json'))
for ci, case in enumerate(cases['benchmarks']):
    tot = collections.Counter()
    nexp = []
    for seed in range(40):
        c = dict(case); c['seed'] = 5000 + seed
        d = ref.generate_input(**c, device='cpu')
        ids = d['topk_ids'] - d['config']['local_start']
        ids = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(ids.flatten(), minlength=32)
        nexp.append(int((cnt > 0).sum()))
        for n in cnt.tolist():
            if n == 0: continue
            cls = 'A8' if n <= 8 else 'A16' if n <= 16 else 'W32' if n <= 32 else 'W48' if n <= 48 else 'W64' if n <= 64 else 'W>64'
            tot[cls] += 1
    s = sum(tot.values())
    print(f"{case.get('load', ci)!s:12s} bs {case['bs']:3d} experts {sum(nexp)/len(nexp):5.1f} | " + ' '.join(f'{k} {100*v/s:4.1f}%' for k, v in sorted(tot.items())))
