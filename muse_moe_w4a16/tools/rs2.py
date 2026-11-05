import sys, torch, math
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
shapes = [('d1',1),('d16',16),('d32',32),('v1',8),('v16',128),('v32',256)]
for name, bs in shapes:
    ne_l=[]; hist=[]
    for seed in range(200):
        d = ref.generate_input(bs, 'ep8', 777000+seed, device='cpu')
        ids = d['topk_ids']
        ids = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(ids.flatten(), minlength=32)
        ne_l.append(int((cnt>0).sum()))
        hist.append(sorted(cnt[cnt>0].tolist(), reverse=True))
    t = torch.tensor(ne_l, dtype=torch.float)
    # per-expert token-count classes
    allc = [c for h in hist for c in h]
    a8 = sum(1 for c in allc if c<=8)/len(allc); w16=sum(1 for c in allc if 8<c<=16)/len(allc); wbig=sum(1 for c in allc if c>16)/len(allc)
    med = t.median().item()
    print(f"{name}: experts mean {t.mean():.2f} med {med:.0f} [{t.min():.0f}-{t.max():.0f}]  A8 {a8:.2f} W9-16 {w16:.2f} W17+ {wbig:.2f}  floor@4.45 {t.mean()*28.3/4.45:.1f}us  ex: {hist[0][:12]}")
