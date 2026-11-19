"""distill the all-signal GBR: permutation importance (on span rows of the held-out half) and shallow trees
(depth 2 / 3) that override (ii); held-out by half. SPAN_MODE selects the span definition."""
import numpy as np, common as C, seqeval as E
from sklearn.tree import DecisionTreeRegressor, export_text
import mlbound as M  # trains GBRs, sets _pred_ho

# permutation importance on live span rows: drop in sum of d over rows where pred>0.5 (proxy)
import rows
units = E.SETS['span'].units
Xs, ds, ps, hs = [], [], [], []
for r, kind, (k0, n) in units:
    t = r['_tab']; sl = slice(k0, k0 + n); lv = ((t['m'] >= 3) & (t['a'] < 7))[sl]
    Xs.append(M.X_of(t)[sl][lv]); ds.append(t['d'][sl][lv]); hs.append(np.full(lv.sum(), r['half']))
X = np.concatenate(Xs); d = np.concatenate(ds); h = np.concatenate(hs)
def score(Xp):
    pr = np.where(h == 0, M.models[1].predict(Xp), M.models[0].predict(Xp))
    return d[pr > 0.5].sum()
base = score(X); rng = np.random.default_rng(0)
imp = []
for i, f in enumerate(M.FE):
    Xp = X.copy(); Xp[:, i] = rng.permutation(Xp[:, i]); imp.append((base - score(Xp), f))
imp.sort(reverse=True)
print('per-row net tokens on live span rows with pred>0.5 (held-out models):', base, '| permutation drop by feature:', ', '.join(f'{f} {v:+.0f}' for v, f in imp[:12]))
# shallow trees overriding (ii): target d, rows = live rows of the half's agentic records
for depth in (2, 3):
    trees = {}
    for hh in (0, 1):
        Xt, yt = [], []
        for r in E.P:
            if r['half'] != hh or r['group'] != 'agentic':
                continue
            t = r['_tab']; lv = (t['m'] >= 3) & (t['a'] < 7) & r['valid']
            Xt.append(M.X_of(t)[lv]); yt.append(t['d'][lv])
        tr = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=100, random_state=0).fit(np.concatenate(Xt), np.concatenate(yt))
        trees[hh] = tr
        print(f'-- depth {depth} tree fitted on half {hh}:\n' + export_text(tr, feature_names=M.FE, decimals=3))
    for th in (0.5, 1.0):
        def accf(r, th=th):
            t = r['_tab']; tr = trees[1 - r['half']] if r['kind'] == 'prompt' else trees[0]
            pr = tr.predict(M.X_of(t)); lv = (t['m'] >= 3) & (t['a'] < 7)
            use = (t['u_cons'] & ~(lv & (pr < -th))) | (lv & (pr > th))
            return np.where(use, t['chain'], t['walk'])
        res = {k: U.run(accf)[0] for k, U in E.SETS.items()}
        E.report(f'TREE depth {depth} override (ii) |pred|>{th}', {0: '-', 1: '-'}, '-', res)
