"""bound: a gradient-boosted regressor of d = chain lead - walk lead on ALL signals (per row, live rows), trained on
the pooled agentic rows of one half, substitutes iff predicted d > theta; sequential held-out v (ii). Also the
in-sample ceiling (trained on everything incl. the test rows) and variants: model only overrides (ii) on its most
confident rows."""
import sys, time
import numpy as np, common as C, seqeval as E
from sklearn.ensemble import HistGradientBoostingRegressor

t0 = time.time()
FE = ['m', 'a', 'ma', 'pf', 'entf', 'margf', 'pcdf', 'rankf', 'minpw_tail', 'minpw_all', 'firstlow_rel', 'lw1', 'lc1', 'lw3', 'lc3', 'lw7', 'lc7',
      'inlat_rel', 'Ew', 'Ec', 'dist', 'g2', 'g3', 'nocc', 'nagree_past', 'nwalk_sup', 'frac_agree', 'mext', 'm64', 'c2walk', 'lr1', 'lr3', 'dE']
SETS_ONLY = sys.argv[1:] if len(sys.argv) > 1 else None
for r in E.P + E.F:
    t = r['_tab']
    t['_p3'] = np.prod(r['pw'][:, :3], axis=1)
    t['_g2rel'] = np.where(t['g2'] >= 0, t['g2'] - t['a'], -9)
    t['_g3rel'] = np.where(t['g3'] >= 0, t['g3'] - t['a'], -9)
FE += ['_p3', '_g2rel', '_g3rel']


def X_of(t):
    return np.stack([t[f].astype(np.float64) for f in FE], 1)


def train(recs, span_w=1.0):
    Xs, ys, ws = [], [], []
    for r in recs:
        t = r['_tab']; lv = (t['m'] >= 3) & (t['a'] < 7) & r['valid']
        Xs.append(X_of(t)[lv]); ys.append(t['d'][lv].astype(float)); ws.append(np.ones(lv.sum()))
    X = np.concatenate(Xs); y = np.concatenate(ys); w = np.concatenate(ws)
    mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    mdl.fit(X, y, sample_weight=w)
    return mdl


AGP = [r for r in E.P if r['group'] == 'agentic']
GEP = [r for r in E.P if r['group'] != 'agentic']
models = {}
for h in (0, 1):
    models[h] = train([r for r in E.P if r['half'] == h])
models['all'] = train(E.P)
print(f'trained in {time.time()-t0:.0f}s', flush=True)
for r in E.P + E.F:
    t = r['_tab']; X = X_of(t)
    lv = (t['m'] >= 3) & (t['a'] < 7)
    if r['kind'] == 'prompt':
        t['_pred_ho'] = np.where(lv, models[1 - r['half']].predict(X), -99)
    else:
        t['_pred_ho'] = np.where(lv, models['all'].predict(X), -99)
    t['_pred_in'] = np.where(lv, models['all'].predict(X), -99)


def mk(theta, key):
    return lambda t: t[key] > theta


for key, lab in (('_pred_ho', 'GBR held-out (fit on other half; fresh: fit all prompt)'), ('_pred_in', 'GBR IN-SAMPLE ceiling (fit on all prompt incl. test)')):
    for theta in (-0.5, -0.25, 0.0, 0.25, 0.5, 1.0):
        res = {k: U.run(E.accf_static(mk(theta, key)))[0] for k, U in E.SETS.items()}
        E.report(f'{lab[:30]} theta {theta}', {0: '-', 1: '-'}, '-', res)
    # override (ii) only where the model is confident
    for th in (0.5, 1.0, 1.5):
        f = lambda t, th=th, key=key: (t['u_cons'] & ~(t[key] < -th)) | (t[key] > th)
        res = {k: U.run(E.accf_static(f))[0] for k, U in E.SETS.items()}
        E.report(f'{lab[:22]} (ii)+override |pred|>{th}', {0: '-', 1: '-'}, '-', res)
print(f'done {time.time()-t0:.0f}s')
