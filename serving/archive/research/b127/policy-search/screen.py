"""per-row screen: for each signal, best single threshold to ADD substitutions where (ii) keeps the walk, or VETO
where (ii) substitutes, optionally within a consensus class. In-sample on each set (an optimistic bound), plus
fit on pooled agentic rows of half A -> test on span rows of half B and the reverse."""
import numpy as np, common as C, rows
P, F = C.load(); AG = [r for r in P if r['group'] == 'agentic']
SETS = {'span': rows.rows_of(C.Units(AG, 'span')), 'pool': rows.rows_of(C.Units(AG, 'pooled')),
        'fresh': rows.rows_of(C.Units(F, 'fresh')), 'clip': rows.rows_of(C.Units(F, 'clip'))}
FEATS = ['pf', 'entf', 'margf', 'pcdf', 'rankf', 'minpw_tail', 'minpw_all', 'firstlow_rel', 'lw1', 'lc1', 'lw3', 'lc3', 'lw7', 'lc7',
         'inlat_rel', 'Ew', 'Ec', 'dist', 'nocc', 'nagree_past', 'nwalk_sup', 'frac_agree', 'mext', 'm64', 'm', 'ma', 'c2walk',
         'lr1', 'lr3', 'lr7', 'dE', 'g3', 'g2rel', 'g3rel']


def derived(T):
    eps = 1e-12
    T['lr1'] = np.log(T['lc1'] + eps) - np.log(T['lw1'] + eps)
    T['lr3'] = np.log(T['lc3'] + eps) - np.log(T['lw3'] + eps)
    T['lr7'] = np.log(T['lc7'] + eps) - np.log(T['lw7'] + eps)
    T['dE'] = T['Ec'] - T['Ew']
    T['g2rel'] = np.where(T['g2'] >= 0, T['g2'] - T['a'], -9)
    T['g3rel'] = np.where(T['g3'] >= 0, T['g3'] - T['a'], -9)


for T in SETS.values():
    derived(T)
CLASSES = {'all': lambda T: np.ones(len(T['d']), bool), 'uniq': lambda T: T['g2'] == -1,
           'split': lambda T: (T['g2'] >= 0) & (T['g2'] <= T['a']), 'agree': lambda T: T['g2'] > T['a']}


def best_thr(f, d, sel):
    """best threshold t and side: select rows sel & (f > t) or sel & (f <= t), maximise sum d. returns (gain, side, t)."""
    x = f[sel]; y = d[sel]
    if len(x) == 0:
        return 0.0, '>', np.inf
    o = np.argsort(x, kind='stable'); xs = x[o]; ys = y[o]
    cs = np.concatenate([[0], np.cumsum(ys)])  # cs[i] = sum of first i
    tot = cs[-1]
    # cut between distinct values: left = first i (x <= xs[i-1]), right = rest
    idx = np.nonzero(np.concatenate([xs[1:] != xs[:-1], [True]]))[0] + 1
    left = cs[idx]; right = tot - left
    bl = left.argmax(); br = right.argmax()
    best = (0.0, '>', np.inf)
    if left[bl] > best[0]:
        best = (float(left[bl]), '<=', float(xs[idx[bl] - 1]))
    if right[br] > best[0]:
        best = (float(right[br]), '>', float(xs[idx[br] - 1]))
    if tot > best[0]:
        best = (float(tot), '>', -np.inf)
    return best


def apply(f, side, t):
    return f <= t if side == '<=' else f > t


out = []
for mode in ('add', 'veto'):
    for cl, cf in CLASSES.items():
        for fe in FEATS:
            res = {}
            for sn, T in SETS.items():
                reg = T['live'] & (~T['u_cons'] if mode == 'add' else T['u_cons']) & cf(T)
                dd = T['d'] if mode == 'add' else -T['d']
                res[sn] = best_thr(T[fe].astype(float), dd, reg)
            # held-out: fit on pooled rows of one half, apply to span rows of the other half (+ fresh, clip with each fit)
            ho = 0.0; hof = []
            Tp, Ts = SETS['pool'], SETS['span']
            for h in (0, 1):
                regp = Tp['live'] & (~Tp['u_cons'] if mode == 'add' else Tp['u_cons']) & cf(Tp) & (Tp['half'] == h)
                ddp = Tp['d'] if mode == 'add' else -Tp['d']
                g, side, t = best_thr(Tp[fe].astype(float), ddp, regp)
                regs = Ts['live'] & (~Ts['u_cons'] if mode == 'add' else Ts['u_cons']) & cf(Ts) & (Ts['half'] == 1 - h)
                dds = Ts['d'] if mode == 'add' else -Ts['d']
                ho += dds[regs & apply(Ts[fe].astype(float), side, t)].sum()
                for sn in ('fresh', 'clip'):
                    Tf = SETS[sn]
                    regf = Tf['live'] & (~Tf['u_cons'] if mode == 'add' else Tf['u_cons']) & cf(Tf)
                    ddf = Tf['d'] if mode == 'add' else -Tf['d']
                    hof.append(ddf[regf & apply(Tf[fe].astype(float), side, t)].sum())
            out.append((mode, cl, fe, res['span'][0], res['pool'][0], ho, hof, res))
out.sort(key=lambda x: -x[5])
print("mode class feature | in-sample best per-row tokens: span / pooled | HELD-OUT (fit pooled half -> span other half) | fresh, clip with fit A / fit B")
for mode, cl, fe, gs, gp, ho, hof, res in out[:45]:
    print(f"{mode:<4} {cl:<5} {fe:<12} | {gs:6.0f} ({res['span'][1]}{res['span'][2]:.4g}) / {gp:6.0f} ({res['pool'][1]}{res['pool'][2]:.4g}) | HO span {ho:+5.0f} | fresh {hof[0]:+4.0f} {hof[2]:+4.0f} clip {hof[1]:+3.0f} {hof[3]:+3.0f}")
