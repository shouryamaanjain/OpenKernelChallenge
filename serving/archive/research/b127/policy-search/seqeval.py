"""sequential held-out evaluation of rule families against (ii) = union + consensus (0.999 / 0.5)."""
import itertools, sys, time
import numpy as np, common as C, rows

P, F = C.load(); AG = [r for r in P if r['group'] == 'agentic']
for r in P + F:
    r['_tab'] = rows.table(r)
    t = r['_tab']; eps = 1e-12
    t['lr1'] = np.log(t['lc1'] + eps) - np.log(t['lw1'] + eps)
    t['lr3'] = np.log(t['lc3'] + eps) - np.log(t['lw3'] + eps)
    t['dE'] = t['Ec'] - t['Ew']
SETS = {'span': C.Units(AG, 'span'), 'first50': C.Units(AG, 'span', 'first'), 'later': C.Units(AG, 'span', 'later'),
        'clip': C.Units(F, 'clip'), 'fresh': C.Units(F, 'fresh'), 'pool': C.Units(AG, 'pooled')}
HALF = {k: np.array([u[0].get('half', -1) for u in U.units]) for k, U in SETS.items()}
REC = {k: np.array([u[0].get('rid', -1) for u in U.units]) for k, U in SETS.items()}


def accf_static(usefn):
    def f(r):
        t = r['_tab']
        return np.where(usefn(t), t['chain'], t['walk'])
    return f


def run_stateful(U, decide, init):
    """decide(t, k, state) -> (acc, observe) ; state updated in place by observe."""
    S, T = [], []
    for r, kind, arg in U.units:
        t = r['_tab']
        st = dict(init)
        if kind in ('span', 'spanf', 'spanl'):
            k0, n = arg[0], arg[1]
            p, steps, vis = 0, 0, []
            while p < n:
                k = k0 + p; vis.append(k); steps += 1
                acc = decide(t, k, st); p += 1 + int(acc)
            if kind == 'spanf':
                s = sum(1 for x in vis if x - k0 < arg[2]); tok = min(n, arg[2])
            elif kind == 'spanl':
                s = sum(1 for x in vis if x - k0 >= arg[2]); tok = max(0, n - arg[2])
            else:
                s, tok = steps, n
        elif kind == 'pooled':
            p, s, tok = 0, 0, 0; v = r['valid']; nn = len(v)
            while p < nn and v[p]:
                acc = decide(t, p, st); s += 1; tok += 1 + int(acc); p += 1 + int(acc)
        else:
            n_out = arg; p, s = 0, 0
            while p < n_out - 1:
                acc = decide(t, p, st); s += 1; p += 1 + int(acc)
            tok = n_out
        S.append(s); T.append(tok)
    return np.array(S, float), np.array(T, float)


def base_use(t):
    return t['u_cons']


BASE = {k: U.run(accf_static(base_use))[0] for k, U in SETS.items()}
UNION = {k: U.run(accf_static(lambda t: t['u_union']))[0] for k, U in SETS.items()}


def eval_static(mk, grid, label, fit_sets=('span', 'pool')):
    """mk(params) -> usefn(t). Fit on half h (objective: sum over fit_sets of relative steps v base), test on 1-h."""
    cache = {}

    def steps(params, k):
        key = (params, k)
        if key not in cache:
            cache[key] = SETS[k].run(accf_static(mk(*params)))[0]
        return cache[key]

    def obj(params, h):
        return sum(steps(params, k)[HALF[k] == h].sum() / BASE[k][HALF[k] == h].sum() for k in fit_sets)

    fits = {}
    for h in (0, 1):
        fits[h] = min(grid, key=lambda g: (obj(g, h), g))
    fit_all = min(grid, key=lambda g: (obj(g, 0) + obj(g, 1), g))
    res = {}
    for k in SETS:
        if k in ('clip', 'fresh'):
            S = steps(fit_all, k)
        else:
            S = np.where(HALF[k] == 0, steps(fits[1], k), steps(fits[0], k))
        res[k] = S
    return fits, fit_all, res


def report(label, fits, fit_all, res, extra=''):
    out = []
    for k in ('span', 'first50', 'later', 'clip', 'fresh', 'pool'):
        S = res[k]; g = C.gain_v(S, BASE[k])
        if k == 'span':
            lo, hi = C.boot(S, BASE[k]); lo2, hi2 = C.boot(S, BASE[k], groups=REC[k])
            out.append(f"span {g:+.2f}% [{lo:+.2f},{hi:+.2f}] rec[{lo2:+.2f},{hi2:+.2f}] ({int(S.sum())} v {int(BASE[k].sum())})")
        elif k in ('pool',):
            lo, hi = C.boot(S, BASE[k]); out.append(f"pool {g:+.2f}% [{lo:+.2f},{hi:+.2f}]")
        elif k in ('clip', 'fresh'):
            lo, hi = C.boot(S, BASE[k]); out.append(f"{k} {g:+.2f}% [{lo:+.2f},{hi:+.2f}] ({int(S.sum())} v {int(BASE[k].sum())})")
        else:
            lo, hi = C.boot(S, BASE[k]); out.append(f"{k} {g:+.2f}% [{lo:+.2f},{hi:+.2f}]")
    line = f"{label:<44} fitA {fits[0]} fitB {fits[1]} all {fit_all} | " + ' | '.join(out) + extra
    print(line, flush=True)
    return line
