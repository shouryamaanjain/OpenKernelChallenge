import sys, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
from reference import generate_input
import statistics as st
for bs in (1, 8, 16, 32, 128, 256):
    dist, routes, toks = [], [], []
    for seed in range(1000, 1300):
        d = generate_input(bs, "ep8", seed)
        ids = d["topk_ids"].flatten()
        loc = ids[ids < 32]
        cnt = torch.bincount(loc.long(), minlength=32)
        dist.append(int((cnt > 0).sum())); routes.append(int(loc.numel()))
        toks.append(sorted(cnt.tolist(), reverse=True))
    md = st.median(dist); mr = st.median(routes)
    mean_d = sum(dist) / len(dist)
    byts = mean_d * 3 * 4096 * 4096 * 0.5625
    print(f"bs {bs:4d}: distinct mean {mean_d:5.2f} med {md} | routes mean {sum(routes)/len(routes):6.1f} | byte floor @4.67TB/s {byts/4.67e12*1e6:6.1f} us | top counts {[round(sum(t[i] for t in toks)/len(toks),1) for i in range(8)]}")
