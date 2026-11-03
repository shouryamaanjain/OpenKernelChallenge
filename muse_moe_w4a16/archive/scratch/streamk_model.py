"""Offline model of the external W path's stream-K split: per-CTA predicted phase times from the routing, the
production cost tables and measured H200 per-N stage times (xlab76/81 useg). Shows whether the cost model alone
predicts the observed phase-A end spread. usage (container, GPU for the input generator):
python scratch/streamk_model.py bs seed [bs seed ...]"""
import sys, torch
SK_T, FT_T, G = 8, 64, 132
TA = {2: (112, 135, 140, 158, 173, 185, 200, 207), 3: (112, 135, 140, 158, 173, 185, 200, 207), 0: (88, 135, 140, 158, 173, 185, 200, 207)}
TB = {2: (100, 104, 115, 123, 132, 144, 156, 174), 3: (100, 104, 115, 123, 132, 144, 156, 174), 0: (92, 104, 115, 123, 132, 144, 156, 174)}
# H200 measured us per stage by n-tiles (phase A, B), xlab76/81 useg medians; N48/N56 interpolated
TMA = {1: 1.00, 2: 1.13, 3: 1.19, 4: 1.27, 5: 1.35, 6: 1.44, 7: 1.54, 8: 1.63}
TMB = {1: 0.94, 2: 1.05, 3: 1.10, 4: 1.18, 5: 1.27, 6: 1.36, 7: 1.45, 8: 1.54}


def inputs(bs, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device="cuda")
    scores = torch.rand((bs, 256), generator=gen, device="cuda")
    z = torch.randn((256,), generator=gen, device="cuda")
    u = torch.rand((256,), generator=gen, device="cuda").clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    ids = scores.topk(8, dim=-1).indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return ids


def model(bs, seed):
    ids = inputs(bs, seed).flatten()
    cnt = torch.bincount(ids[ids < 32], minlength=32).tolist()
    fat, skinny = [], []
    for e in range(32):
        t = cnt[e]
        if t > SK_T:
            for q in range((t + FT_T - 1) // FT_T):
                fat.append(min(FT_T, t - q * FT_T))
        elif t > 0:
            skinny.append(t)
    jobs = fat + skinny
    b = 0 if bs <= 48 else 1 if bs <= 96 else 2 if bs <= 192 else 3
    out = []
    for pb, sh, tab, tm in ((0, 9, TA.get(b, TA[3]), TMA), (1, 8, TB.get(b, TB[3]), TMB)):
        nst = 1 << sh
        # stage list in linear order: (job, cost, time)
        costs = [tab[min(8, (c + 7) // 8) - 1] for c in jobs]
        times = [tm[min(8, (c + 7) // 8)] for c in jobs]
        pre = [0]
        for c in costs:
            pre.append(pre[-1] + c * nst)
        tot = pre[-1]
        def stage_at(x):
            j = max(i for i in range(len(jobs)) if pre[i] <= x) if x < tot else len(jobs) - 1
            return j * nst + min(nst - 1, (x - pre[j]) // costs[j])
        per = []
        for c in range(G):
            g0 = stage_at(tot * c // G)
            g1 = len(jobs) * nst if c == G - 1 else stage_at(tot * (c + 1) // G)
            t = sum(times[s // nst] for s in range(g0, g1))
            nseg = len(set(s // 16 for s in range(g0, g1)))
            per.append((t, g1 - g0, nseg))
        ts = sorted(p[0] for p in per)
        out.append((pb, ts[0], ts[len(ts) // 2], ts[int(len(ts) * 0.9)], ts[-1]))
        late = sorted(range(G), key=lambda c: -per[c][0])[:8]
        early = sorted(range(G), key=lambda c: per[c][0])[:6]
        print(f"   phase {'AB'[pb]} latest CTAs: " + " ".join(f"c{c}:{per[c][0]:.0f}" for c in late) +
              " | earliest: " + " ".join(f"c{c}:{per[c][0]:.0f}" for c in early), flush=True)
    mx = max(cnt)
    print(f"bs={bs} s{seed} experts={sum(1 for c in cnt if c)} max={mx} jobs={len(jobs)} (fat {len(fat)}): " +
          " | ".join(f"phase {'AB'[pb]} predicted stage-time min {a:.1f} med {m:.1f} p90 {p:.1f} max {x:.1f} (spread {x - a:.1f})"
                     for pb, a, m, p, x in out), flush=True)


args = [int(a) for a in sys.argv[1:]]
for i in range(0, len(args), 2):
    model(args[i], args[i + 1])
