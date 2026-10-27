import sys, torch, statistics
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
EB = 28.3e6
for bs in (1, 16, 32, 8, 128, 256):
    rows = []
    for seed in range(300):
        d = ref.generate_input(bs=bs, sharding='ep8', seed=1000 + seed, device='cuda')
        ids = d['topk_ids'].long().flatten()
        loc = ids[ids < 32]
        cnt = torch.bincount(loc, minlength=32)
        nz = cnt[cnt > 0]
        ne = len(nz); npairs = int(nz.sum()); mx = int(nz.max())
        nw = int((nz >= 9).sum()); wpairs = int(nz[nz >= 9].sum())
        passes = int(((nz[nz >= 9] + 63) // 64).sum())
        flops = npairs * 2 * 50.33e6
        rows.append((ne, npairs, mx, nw, wpairs, passes, ne * EB / 4.8e6, flops / 989e6))
    f = lambda i: statistics.mean(r[i] for r in rows)
    q = lambda i, p: sorted(r[i] for r in rows)[int(p * (len(rows) - 1))]
    print(f'bs {bs:3d}: experts {f(0):5.1f} [{q(0,0.1)}-{q(0,0.9)}] pairs {f(1):5.1f} max {f(2):5.1f} [{q(2,.1)}-{q(2,.9)}] '
          f'Wexp {f(3):4.1f} Wpairs {f(4):5.1f} Wpasses {f(5):4.1f} | floor mem {f(6):6.1f} us, tensor {f(7):5.1f} us', flush=True)
