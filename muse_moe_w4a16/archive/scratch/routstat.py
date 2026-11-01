import sys, torch, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
for bs in (1, 8, 16, 32):
    rows = []
    for seed in range(300):
        d = ref.generate_input(bs, 'ep8', seed=1000003 * bs + seed, device='cpu')
        ids = d['topk_ids'].flatten()
        loc = ids[(ids >= 0) & (ids < 32)]
        cnt = torch.bincount(loc, minlength=32)
        ne = int((cnt > 0).sum()); mx = int(cnt.max())
        fat = cnt[cnt > 8]
        extra = int(((fat + 63) // 64 - 1).sum())  # extra job streams of fat experts
        rows.append((ne, mx, extra, int(loc.numel())))
    ne = [r[0] for r in rows]; mx = sorted(r[1] for r in rows); ex = [r[2] for r in rows]; pr = [r[3] for r in rows]
    print(f"bs {bs}: experts med {statistics.median(ne)} | pairs med {statistics.median(pr)} | max/expert p10 {mx[30]} med {mx[150]} p90 {mx[270]} | "
          f"extra streams mean {statistics.mean(ex):.2f} (frac>0 {sum(1 for e in ex if e)/len(ex):.2f}) | extra bytes / unique {statistics.mean(e/n for e,n in zip(ex,ne))*100:.1f}%")
