import sys, torch, collections, statistics as S
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as R
for bs in (1, 8, 16, 32):
    ds=[]; hist=collections.Counter()
    for seed in range(200):
        d = R.generate_input(bs, "ep8", 5000 + seed, device="cpu")
        ids = d["topk_ids"]; lo = d["config"]["local_start"]; cnt = d["config"]["local_count"]
        loc = ids[(ids >= lo) & (ids < lo + cnt)] - lo
        c = torch.bincount(loc, minlength=cnt)
        nz = c[c > 0]
        ds.append(len(nz))
        for v in nz.tolist(): hist[v]+=1
    tot=sum(hist.values())
    print(f"bs{bs}: distinct mean {S.mean(ds):.2f} min {min(ds)} max {max(ds)}; tokens/expert:", ' '.join(f'{k}:{100*hist[k]/tot:.0f}%' for k in sorted(hist)[:16]), flush=True)
