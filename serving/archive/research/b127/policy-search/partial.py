"""signal 5: partial substitution / alternative proposals (re-walk after the chain's fork token; second occurrence's
continuation). Held-out sequential v (ii)."""
import pickle, time
import numpy as np, common as C, seqeval as E

X = pickle.load(open('/home/ubuntu/okc-work/serving/research/b127/policy-search/feat2.pkl', 'rb'))
for r in E.P + E.F:
    t = r['_tab']; t.update(X[r['name']])
    t['_live'] = (t['m'] >= 3) & (t['a'] < 7)
    t['split'] = (t['g2'] >= 0) & (t['g2'] <= t['a'])
    t['c2l'] = np.maximum(t['c2l'], 0)


def eval_acc(mk, grid, label):
    cache = {}

    def steps(p, k):
        if (p, k) not in cache:
            f = mk(*p)
            cache[(p, k)] = E.SETS[k].run(lambda r: f(r['_tab']))[0]
        return cache[(p, k)]

    def obj(p, h):
        return sum(steps(p, k)[E.HALF[k] == h].sum() / E.BASE[k][E.HALF[k] == h].sum() for k in ('span', 'pool'))
    fits = {h: min(grid, key=lambda g: (obj(g, h), g)) for h in (0, 1)}
    fa = min(grid, key=lambda g: (obj(g, 0) + obj(g, 1), g))
    res = {k: (steps(fa, k) if k in ('clip', 'fresh') else np.where(E.HALF[k] == 0, steps(fits[1], k), steps(fits[0], k))) for k in E.SETS}
    return E.report(label, fits, fa, res)


def base_acc(t):
    return np.where(t['u_cons'], t['chain'], t['walk'])


# bounds
eval_acc(lambda: (lambda t: np.where(t['u_cons'], np.maximum(t['chain'], t['rew']), t['walk'])), [()], 'BOUND (ii) subs take max(chain, rew)')
eval_acc(lambda: (lambda t: np.where(t['u_cons'] & t['split'], np.maximum(t['chain'], t['c2l']), base_acc(t))), [()], 'BOUND (ii) split subs take max(chain, c2)')
eval_acc(lambda: (lambda t: np.where(~t['u_cons'] & t['split'] & t['_live'], np.maximum(t['walk'], t['c2l']), base_acc(t))), [()], 'BOUND (ii) split keeps: max(walk, c2)')
# P1: re-walk instead of the chain when the lattice prefers it
eval_acc(lambda b: (lambda t: np.where(t['u_cons'] & (t['rewE'] > t['Ec'] + b), t['rew'], base_acc(t))), [(b,) for b in (-1, -0.5, 0, 0.5, 1, 2, 3, 99)], 'P1 subs: rew iff E_lat(rew) > E_lat(chain)+b')
eval_acc(lambda x: (lambda t: np.where(t['u_cons'] & (t['inlat_rel'] <= x), t['rew'], base_acc(t))), [(x,) for x in (-1, 0, 1, 2, 3)], 'P1b subs: rew iff chain leaves lattice <= x after fork')
# P2: second occurrence's continuation where (ii) keeps the walk in the split class
eval_acc(lambda x: (lambda t: np.where(~t['u_cons'] & t['split'] & t['_live'] & (t['c2walk'] == 0) & (t['c2f'] > x), t['c2l'], base_acc(t))),
         [(x,) for x in (0.0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 2.0)], 'P2 split keeps: c2 iff c2 fork tok lattice p > x')
# P3: in the split class, (ii)'s substitutions take c2 when the lattice prefers it
eval_acc(lambda b: (lambda t: np.where(t['u_cons'] & t['split'] & (t['c2E'] > t['Ec'] + b), t['c2l'], base_acc(t))), [(b,) for b in (-1, 0, 0.5, 1, 99)], 'P3 split subs: c2 iff E_lat(c2) > E_lat(chain)+b')
