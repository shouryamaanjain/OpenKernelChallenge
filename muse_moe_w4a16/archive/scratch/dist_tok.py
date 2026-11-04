import sys, torch, collections
sys.path.insert(0, '.')
import reference as R
for bs in (1, 8, 16, 32, 128, 256):
    tot = collections.Counter(); ds = []; mx = []; over64 = []; routes = []
    for seed in range(40):
        d = R.generate_input(bs, "ep8", 1000 + seed, device="cpu")
        ids = d["topk_ids"]; lo = d["config"]["local_start"]; cnt = d["config"]["local_count"]
        loc = ids[(ids >= lo) & (ids < lo + cnt)] - lo
        c = torch.bincount(loc, minlength=cnt)
        nz = c[c > 0]
        ds.append(len(nz)); mx.append(int(c.max())); routes.append(int(c.sum()))
        over64.append(int(((c + 63) // 64).sum() - len(nz)))
        for v in sorted(nz.tolist(), reverse=True): tot[min(v, 999)] += 1
    import statistics as S
    print(f"bs{bs}: distinct {S.mean(ds):.2f}  routes {S.mean(routes):.1f}  max/expert {S.mean(mx):.1f} (max {max(mx)})  extra 64-chunks {S.mean(over64):.2f}")
