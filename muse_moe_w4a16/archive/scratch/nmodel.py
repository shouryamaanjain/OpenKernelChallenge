import sys, torch, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
import numpy as np
# DRAM-streamed stage cycles at grid 86 (bench/wgsrep.py, H200-like per-SM bandwidth)
pts = [(8,1866),(16,1887),(32,2076),(64,2583)]
def f(n):
    if n <= 8: return 1866
    for (a,fa),(b,fb) in zip(pts, pts[1:]):
        if n <= b: return fa + (fb-fa)*(n-a)/(b-a)
    return 2583 + (n-64)*(2583-2076)/32
for bs in (16, 32, 128, 256):
    rat=[]; dist=[]
    for seed in range(100):
        d = ref.generate_input(bs, 'ep8', seed=7919*bs+seed, device='cpu')
        ids = d['topk_ids'].flatten(); loc = ids[ids < 32]
        cnt = torch.bincount(loc, minlength=32).tolist()
        ns = [c for c in cnt if c > 0]
        # pad N to multiple of 8; split > 64 into chunks of <= 64 re-reading weights? (assume one pass, N as is)
        tot = sum(f(((n+7)//8)*8) for n in ns)
        rat.append(tot / (len(ns)*1870.0))
        dist.append(sorted(ns, reverse=True))
    print(f"bs {bs}: mean stage cost / DRAM = {statistics.mean(rat):.3f}; example N sorted: {dist[0][:12]} ... ({len(dist[0])} experts)")
