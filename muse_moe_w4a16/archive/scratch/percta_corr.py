"""Correlate observed per-CTA phase ends (lab 'xlab percta' lines) with the stream-K model's per-CTA predicted stage
time (scratch/streamk_model.py logic, per-N stage times taken from the same log's 'stage us by N' lines).
usage (container): python scratch/percta_corr.py lab.log"""
import re, sys, torch
sys.argv = sys.argv[:2]
log = open(sys.argv[1]).read().splitlines()
SK_T, FT_T, G = 8, 64, 132
TA = {0: (88, 135, 140, 158, 173, 185, 200, 207), 2: (112, 135, 140, 158, 173, 185, 200, 207), 3: (112, 135, 140, 158, 173, 185, 200, 207)}
TB = {0: (92, 104, 115, 123, 132, 144, 156, 174), 2: (100, 104, 115, 123, 132, 144, 156, 174), 3: (100, 104, 115, 123, 132, 144, 156, 174)}


def inputs(bs, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    torch.randn((bs, 4096), generator=gen, device="cuda")
    scores = torch.rand((bs, 256), generator=gen, device="cuda")
    z = torch.randn((256,), generator=gen, device="cuda")
    u = torch.rand((256,), generator=gen, device="cuda").clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    ids = scores.topk(8, dim=-1).indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    return (ids - 32 * pairs.argmax()) % 256


def corr(a, b):
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) ** 0.5
    vb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb)


cur = None
tn = {}
obs = {}
for l in log:
    m = re.match(r"xlab dbg (\S+) bs=\s*(\d+) s(\d+):", l)
    if m:
        cur = (int(m.group(2)), int(m.group(3)))
    m = re.search(r"phase ([AB]) stage us by N \(segments of >= 4 stages\): (.*)", l)
    if m and cur:
        tn[(cur, m.group(1))] = {int(a) // 8: float(b) for a, b in re.findall(r"N(\d+):([\d.]+)\(", m.group(2))}
    m = re.match(r"xlab percta \S+ bs=(\d+) s(\d+) ([AB]): (.*)", l)
    if m:
        obs[((int(m.group(1)), int(m.group(2))), m.group(3))] = [float(v) for v in m.group(4).split()]
for (key, ph), ends in sorted(obs.items()):
    bs, seed = key
    t = dict(tn.get((key, ph), {}))
    if not t:
        continue
    for k in range(1, 9):  # fill missing n-tile counts by linear interpolation / extrapolation
        if k not in t:
            ks = sorted(t)
            lo = max([x for x in ks if x < k], default=None); hi = min([x for x in ks if x > k], default=None)
            t[k] = t[lo] + (t[hi] - t[lo]) * (k - lo) / (hi - lo) if lo and hi else t[lo or hi]
    ids = inputs(bs, seed).flatten()
    cnt = torch.bincount(ids[ids < 32], minlength=32).tolist()
    fat, skinny = [], []
    for e in range(32):
        c = cnt[e]
        if c > SK_T:
            fat += [min(FT_T, c - q * FT_T) for q in range((c + FT_T - 1) // FT_T)]
        elif c > 0:
            skinny.append(c)
    jobs = fat + skinny
    b = 0 if bs <= 48 else 1 if bs <= 96 else 2 if bs <= 192 else 3
    pb = 0 if ph == "A" else 1
    nst = 512 if pb == 0 else 256
    tab = (TA if pb == 0 else TB)[b if b in TA else 3]
    costs = [tab[min(8, (c + 7) // 8) - 1] for c in jobs]
    pre = [0]
    for c in costs:
        pre.append(pre[-1] + c * nst)
    tot = pre[-1]
    def stage_at(x):
        j = max(i for i in range(len(jobs)) if pre[i] <= x) if x < tot else len(jobs) - 1
        return j * nst + min(nst - 1, (x - pre[j]) // costs[j])
    pred = []
    for c in range(G):
        g0 = stage_at(tot * c // G)
        g1 = len(jobs) * nst if c == G - 1 else stage_at(tot * (c + 1) // G)
        pred.append(sum(t[min(8, (jobs[s // nst] + 7) // 8)] for s in range(g0, g1)))
    ok = [c for c in range(G) if ends[c] > 0]
    r = corr([pred[c] for c in ok], [ends[c] for c in ok])
    o = sorted(ends[c] for c in ok); p_ = sorted(pred)
    print(f"bs={bs} s{seed} phase {ph}: corr(observed end, predicted stage time) {r:+.2f} | observed spread "
          f"{o[-1] - o[0]:.1f} (p90-med {o[int(len(o) * 0.9)] - o[len(o) // 2]:.1f}) | predicted spread {p_[-1] - p_[0]:.1f}", flush=True)
