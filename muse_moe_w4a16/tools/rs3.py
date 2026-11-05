import sys, torch, math
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
shapes = [('d16',16),('d32',32),('v16',128),('v32',256)]
for name, bs in shapes:
    extra=[]; ne=[]; mx=[]; flops=[]
    for seed in range(300):
        d = ref.generate_input(bs, 'ep8', 555000+seed, device='cpu')
        ids = d['topk_ids']; ids = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(ids.flatten(), minlength=32)
        c = cnt[cnt>0]
        P = (c + 63)//64
        extra.append(int((P-1).sum())); ne.append(len(c)); mx.append(int(c.max()))
    e = torch.tensor(extra, dtype=torch.float); n = torch.tensor(ne, dtype=torch.float); m = torch.tensor(mx, dtype=torch.float)
    q = lambda t, p: float(t.quantile(p))
    print(f"{name}: extra passes mean {e.mean():.2f} med {q(e,.5):.0f} p90 {q(e,.9):.0f} | experts {n.mean():.1f} | extra bytes frac mean {(e/n).mean()*100:.1f}% | max/expert med {q(m,.5):.0f} p10 {q(m,.1):.0f} p90 {q(m,.9):.0f} max {m.max():.0f}")
