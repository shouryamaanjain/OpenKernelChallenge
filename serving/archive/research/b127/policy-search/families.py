"""rule families on top of (ii); held-out sequential results. Output: families.txt"""
import itertools, sys, time
import numpy as np, common as C, seqeval as E

t0 = time.time()
LINES = []


def live(t):
    return (t['m'] >= 3) & (t['a'] < 7)


def G(t):
    return t['u_union'] & ~((t['a'] < 7) & (t['m'] >= 3) & (t['ma'] >= 5) & (t['pf'] < 0.95)) | (C_gate(t))


def C_gate(t):
    return (t['m'] >= 12) & (t['_p3'] < 0.7)


def cls_split(t):
    return (t['g2'] >= 0) & (t['g2'] <= t['a'])


def cls_agree(t):
    return t['g2'] > t['a']


def cls_uniq(t):
    return t['g2'] == -1


CLS = {'all': lambda t: np.ones(len(t['m']), bool), 'agree': cls_agree, 'split': cls_split, 'uniq': cls_uniq}


def fork_cons(t, X=None, ta=0.999, td=0.5, tu=0.95):
    x = t['pf'] if X is None else X
    tau = np.where(cls_agree(t), ta, np.where(cls_uniq(t), tu, td))
    return live(t) & (t['ma'] >= 5) & (x < tau)


def ii(t):
    return C_gate(t) | fork_cons(t)


def prep():
    for r in E.P + E.F:
        t = r['_tab']
        # product of the walk's first three picks
        t['_p3'] = np.prod(r['pw'][:, :3], axis=1)
        assert np.array_equal(ii(t), t['u_cons'])


prep()


def qgrid(feat, cls='all', n=14, extra=()):
    v = np.concatenate([r['_tab'][feat][live(r['_tab']) & CLS[cls](r['_tab'])] for r in E.P if r['group'] == 'agentic'])
    v = v[np.isfinite(v)]
    qs = np.unique(np.quantile(v, np.linspace(0.02, 0.98, n)))
    return [(float(x),) for x in qs] + [(float(x),) for x in extra]


def run(label, mk, grid):
    fits, fa, res = E.eval_static(mk, grid, label)
    LINES.append(E.report(label, fits, fa, res))
    return res


# 0. references
for lab, fn in (('(i) union', lambda t: t['u_union']), ('hindsight walk|chain (m>=3)', lambda t: live(t) & (t['d'] > 0))):
    res = {k: U.run(E.accf_static(fn))[0] for k, U in E.SETS.items()}
    LINES.append(E.report(lab, {0: '-', 1: '-'}, '-', res))

# 1. consensus applied to the armed gate too (0 constants), and with a cutoff
run('A0 veto armed subs in split class', lambda: (lambda t: (C_gate(t) & ~cls_split(t)) | fork_cons(t)), [()])
run('A1 veto armed in split if pf>=x', lambda x: (lambda t: (C_gate(t) & ~(cls_split(t) & (t['pf'] >= x))) | fork_cons(t)),
    [(x,) for x in (0.0, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.01)])

# 2. generic ADD / VETO with one threshold on one signal inside a class
FE = [('pf', '<'), ('margf', '<'), ('entf', '>'), ('pcdf', '>'), ('rankf', '<'), ('minpw_tail', '<'), ('lw3', '<'), ('lc3', '>'), ('lr1', '>'), ('lr3', '>'),
      ('dE', '>'), ('Ec', '>'), ('inlat_rel', '>'), ('firstlow_rel', '<'), ('dist', '<'), ('dist', '>'), ('mext', '>'), ('m64', '>'), ('ma', '>'),
      ('nocc', '>'), ('nagree_past', '>'), ('frac_agree', '>'), ('nwalk_sup', '<'), ('g3', '>')]
for cl in ('agree', 'uniq', 'all'):
    for fe, side in FE:
        def mk(x, fe=fe, side=side, cl=cl):
            def f(t):
                c = (t[fe] < x) if side == '<' else (t[fe] > x)
                return ii(t) | (live(t) & (t['ma'] >= 5) & CLS[cl](t) & c)
            return f
        run(f'ADD {cl} {fe}{side}x', mk, qgrid(fe, cl) + [(1e9 if side == '>' else -1e9,)])
for cl in ('split', 'uniq', 'agree', 'all'):
    for fe, side in FE:
        def mk(x, fe=fe, side=side, cl=cl):
            def f(t):
                c = (t[fe] < x) if side == '<' else (t[fe] > x)
                return ii(t) & ~(CLS[cl](t) & c)
            return f
        run(f'VETO {cl} {fe}{side}x', mk, qgrid(fe, cl) + [(1e9 if side == '>' else -1e9,)])

# 3. fork test on another confidence measure (cutoffs for the agree and unique classes; split 0.5-equivalent quantile kept)
for X, sgn in (('margf', 1), ('minpw_tail', 1), ('lw3', 1), ('entf', -1)):
    v = qgrid(X, 'all', 10)
    def mk(ta, tu, X=X, sgn=sgn):
        def f(t):
            x = t[X] * sgn
            tau = np.where(cls_agree(t), ta, np.where(cls_uniq(t), tu, -1e9))
            fk = live(t) & (t['ma'] >= 5) & (x < tau)
            return C_gate(t) | fk | (fork_cons(t) & cls_split(t))
        return f
    grid = [(sgn * a[0], sgn * b[0]) for a in v for b in v]
    run(f'FORK on {X} (agree, unique cutoffs)', mk, grid)

# 4. third occurrence: agree class refined by g3
def mk(ta3, ta2):
    def f(t):
        both = cls_agree(t) & (t['g3'] > t['a'])
        tau = np.where(both, ta3, np.where(cls_agree(t), ta2, np.where(cls_uniq(t), 0.95, 0.5)))
        return C_gate(t) | (live(t) & (t['ma'] >= 5) & (t['pf'] < tau))
    return f
run('THIRD occ: cutoff (g2,g3 agree) , (g2 agree only)', mk, [(a, b) for a in (0.99, 0.999, 0.9999, 1.01) for b in (0.9, 0.95, 0.99, 0.999, 1.01)])

out = '/home/ubuntu/okc-work/serving/research/b127/policy-search/families.txt'
with open(out, 'w') as fh:
    fh.write('\n'.join(LINES) + '\n')
print(f'done {time.time()-t0:.0f}s')
