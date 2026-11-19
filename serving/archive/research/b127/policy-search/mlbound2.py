"""ceilings: (a) GBR on all signals, span rows weighted x10, trained IN-SAMPLE (all prompt rows incl. the test spans):
an optimistic bound for any rule built from these signals; (b) three-way choice walk / chain / re-walk (rew) by two
GBRs (held-out by half and in-sample)."""
import pickle, time
import numpy as np, common as C, seqeval as E
from sklearn.ensemble import HistGradientBoostingRegressor
import mlbound as M  # trains the half models again (prints its own lines)

X2 = pickle.load(open('/home/ubuntu/okc-work/serving/research/b127/policy-search/feat2.pkl', 'rb'))
for r in E.P + E.F:
    r['_tab'].update({k: v for k, v in X2[r['name']].items()})
FE2 = M.FE + ['rewE', 'rew3', 'c2E', 'c2f']
span_rows = {}
for r, kind, (k0, n) in E.SETS['span'].units:
    span_rows.setdefault(r['name'], []).append((k0, n))


def XY(recs, target, wspan=1.0):
    Xs, ys, ws = [], [], []
    for r in recs:
        t = r['_tab']; lv = (t['m'] >= 3) & (t['a'] < 7) & r['valid']
        w = np.ones(len(lv))
        for k0, n in span_rows.get(r['name'], []):
            w[k0:k0 + n] = wspan
        Xs.append(np.stack([t[f].astype(float) for f in FE2], 1)[lv]); ys.append(target(t)[lv].astype(float)); ws.append(w[lv])
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)


def fit(recs, target, wspan=1.0, deep=False):
    X, y, w = XY(recs, target, wspan)
    m = HistGradientBoostingRegressor(max_iter=600 if deep else 300, learning_rate=0.05, max_leaf_nodes=63 if deep else 31,
                                      min_samples_leaf=10 if deep else 40, l2_regularization=0.0 if deep else 1.0, random_state=0)
    m.fit(X, y, sample_weight=w)
    return m


def predict(m, t):
    return m.predict(np.stack([t[f].astype(float) for f in FE2], 1))


tc = lambda t: t['chain'] - t['walk']
tr = lambda t: t['rew'] - t['walk']
# (a) in-sample deep ceiling, span-weighted
mc = fit(E.P, tc, wspan=10.0, deep=True)
for r in E.P + E.F:
    t = r['_tab']; lv = (t['m'] >= 3) & (t['a'] < 7)
    t['_pc_in'] = np.where(lv, predict(mc, t), -99)
for th in (-0.25, 0.0, 0.25, 0.5, 1.0):
    res = {k: U.run(E.accf_static(lambda t, th=th: t['_pc_in'] > th))[0] for k, U in E.SETS.items()}
    E.report(f'CEIL deep GBR in-sample span x10 th {th}', {0: '-', 1: '-'}, '-', res)
# (b) three-way walk / chain / rew, held-out by half
mods = {h: (fit([r for r in E.P if r['half'] == h], tc), fit([r for r in E.P if r['half'] == h], tr)) for h in (0, 1)}
mall = (fit(E.P, tc), fit(E.P, tr))
for r in E.P + E.F:
    t = r['_tab']; lv = (t['m'] >= 3) & (t['a'] < 7)
    mm = mods[1 - r['half']] if r['kind'] == 'prompt' else mall
    t['_pc'] = np.where(lv, predict(mm[0], t), -99); t['_pr'] = np.where(lv, predict(mm[1], t), -99)
    t['_pc_all'] = np.where(lv, predict(mall[0], t), -99); t['_pr_all'] = np.where(lv, predict(mall[1], t), -99)


def three(th, kc, kr):
    def f(r):
        t = r['_tab']
        best = np.maximum(t[kc], t[kr])
        use = best > th
        return np.where(use, np.where(t[kc] >= t[kr], t['chain'], t['rew']), t['walk'])
    return f


for th in (0.0, 0.5, 1.0):
    res = {k: U.run(three(th, '_pc', '_pr'))[0] for k, U in E.SETS.items()}
    E.report(f'3-way walk/chain/rew GBR held-out th {th}', {0: '-', 1: '-'}, '-', res)
    res = {k: U.run(three(th, '_pc_all', '_pr_all'))[0] for k, U in E.SETS.items()}
    E.report(f'3-way GBR in-sample th {th}', {0: '-', 1: '-'}, '-', res)
# (ii) with GBR choosing rew only on (ii)'s substitutions
for th in (0.0, 0.5, 1.0):
    f = lambda r, th=th: np.where(r['_tab']['u_cons'], np.where(r['_tab']['_pr'] - r['_tab']['_pc'] > th, r['_tab']['rew'], r['_tab']['chain']), r['_tab']['walk'])
    res = {k: U.run(f)[0] for k, U in E.SETS.items()}
    E.report(f'(ii) subs: rew iff GBR(rew)-GBR(chain)>{th} held-out', {0: '-', 1: '-'}, '-', res)
