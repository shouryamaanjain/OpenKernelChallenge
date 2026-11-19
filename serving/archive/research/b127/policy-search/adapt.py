"""signal 4: request-local adaptivity. A small per-request tally s (reset at request start = span / reply / record)
updated after each verified step; (ii) modified by the tally. Fit on one half (span + pooled objective), test on the
other; fresh/clip with the fit on all prompt records."""
import itertools, time
import numpy as np, common as C, seqeval as E

t0 = time.time()
for r in E.P + E.F:
    t = r['_tab']
    t['_live'] = (t['m'] >= 3) & (t['a'] < 7)


def make_decide(kneg, kpos, obs, tau_hot, smax=4):
    def decide(t, k, st):
        u = bool(t['u_cons'][k]); lv = bool(t['_live'][k])
        s = st['s']
        use = u
        if kneg is not None and s <= -kneg:
            use = False
        if kpos is not None and s >= kpos and lv and t['ma'][k] >= 5 and t['pf'][k] < tau_hot:
            use = True
        acc = int(t['chain'][k] if use else t['walk'][k])
        if lv:
            d = int(t['d'][k])
            if obs == 'full':
                if d != 0:
                    st['s'] = max(-smax, min(smax, s + (1 if d > 0 else -1)))
            elif obs == 'sent' and use:
                st['s'] = max(-smax, min(smax, s + (1 if acc > t['a'][k] else -1)))
        return acc
    return decide


GRID = []
for obs in ('full', 'sent'):
    for kneg in (None, 1, 2, 3):
        for kpos in (None, 1, 2, 3):
            for tau_hot in ((0.999, 1.01) if kpos is not None else (1.0,)):
                if kneg is None and kpos is None:
                    continue
                GRID.append((obs, kneg, kpos, tau_hot))
cache = {}


def steps(p, k):
    if (p, k) not in cache:
        cache[(p, k)] = E.run_stateful(E.SETS[k], make_decide(p[1], p[2], p[0], p[3]), {'s': 0})[0]
    return cache[(p, k)]


def obj(p, h):
    return sum(steps(p, k)[E.HALF[k] == h].sum() / E.BASE[k][E.HALF[k] == h].sum() for k in ('span', 'pool'))


sanity = E.run_stateful(E.SETS['span'], make_decide(None, None, 'full', 1.0), {'s': 0})[0]
assert sanity.sum() == E.BASE['span'].sum(), (sanity.sum(), E.BASE['span'].sum())
fits = {h: min(GRID, key=lambda g: (obj(g, h), str(g))) for h in (0, 1)}
fa = min(GRID, key=lambda g: (obj(g, 0) + obj(g, 1), str(g)))
res = {}
for k in E.SETS:
    res[k] = steps(fa, k) if k in ('clip', 'fresh') else np.where(E.HALF[k] == 0, steps(fits[1], k), steps(fits[0], k))
E.report('ADAPT tally (obs, kneg, kpos, tau_hot)', fits, fa, res)
# also each grid point in-sample on spans (optimistic) for the record
rows = sorted(GRID, key=lambda g: steps(g, 'span').sum())[:8]
for g in rows:
    print(f'   in-sample {g}: span {int(steps(g, "span").sum())} v {int(E.BASE["span"].sum())}, fresh {int(steps(g, "fresh").sum())} v {int(E.BASE["fresh"].sum())}, clip {int(steps(g, "clip").sum())} v {int(E.BASE["clip"].sum())}, pool {int(steps(g, "pool").sum())} v {int(E.BASE["pool"].sum())}')
print(f'done {time.time()-t0:.0f}s')
